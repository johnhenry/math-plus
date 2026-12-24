/**
 * Runs a `compute` request under a wall-clock and memory limit where the host allows it.
 *
 * The symbolic engine is synchronous and some of its operations (Taylor series, L'Hopital's rule) differentiate
 * without simplifying, so cost can grow exponentially with the input's shape and a static size cap cannot
 * predict it exactly. Where `node:worker_threads` is available and this module is loaded from a `file:` URL, the
 * request runs in a fresh worker that is terminated after {@link computeTimeoutMs} (default 5000 ms) or when it
 * exceeds {@link WORKER_MEMORY_MB} of old-space; the server itself is never blocked or killed. Elsewhere (a
 * browser bundle, JSR over https, a worker that cannot start) the request runs inline, protected only by the
 * static guards in `guards.ts` (which the original simplify, differentiate, integrate and solve do not have). The worker module is looked up lazily through `process.getBuiltinModule`, so
 * importing this file never pulls a Node builtin into a browser bundle.
 *
 * At most {@link MAX_WORKERS} workers run at once (each may use {@link WORKER_MEMORY_MB} MB); further calls wait in a
 * queue, and a call's time limit starts when its worker does. If a worker cannot be started at all (the module is not
 * loadable from where this code runs, the runtime refuses threads) that request runs inline, like the browser case
 * (the next call tries a worker again). Any other worker failure is reported without the runtime's own message,
 * which can name file paths. More than {@link MAX_QUEUED} waiting calls are refused rather than queued.
 */
import { compute, validate, type Request } from "./compute.ts";

/** Old-space limit for one worker. Large enough for the biggest accepted expansion, small enough to be cheap to lose. */
const WORKER_MEMORY_MB = 256;
/** Workers alive at once. Bounds the memory a flood of concurrent calls can claim (4 x 256 MB). */
const MAX_WORKERS = 4;
/** Calls allowed to wait for a free worker before new ones are refused. */
const MAX_QUEUED = 64;
let timeoutMs = 5_000;
let active = 0;
const waiting: Array<() => void> = [];

/** Error codes that mean the worker could not start (as opposed to the computation failing inside it). */
const START_FAILURES = new Set(["MODULE_NOT_FOUND", "ERR_MODULE_NOT_FOUND", "ERR_WORKER_INIT_FAILED", "ERR_WORKER_PATH", "ERR_UNKNOWN_FILE_EXTENSION", "ERR_UNSUPPORTED_DIR_IMPORT", "ERR_INVALID_URL", "ERR_FEATURE_UNAVAILABLE_ON_PLATFORM"]);

/** Bun reports a worker module it cannot load as an error without a `code` (a `BuildMessage`/`ResolveMessage` saying ModuleNotFound). */
function isBundlerResolveError(e: Error & { code?: string }): boolean {
  return e.code === undefined && (e.name === "BuildMessage" || e.name === "ResolveMessage" || /ModuleNotFound|Cannot find module/.test(String(e.message)));
}

async function acquire(): Promise<void> {
  if (active < MAX_WORKERS) {
    active++;
    return;
  }
  if (waiting.length >= MAX_QUEUED) throw new Error("the server is busy with other computations; retry in a moment");
  await new Promise<void>((resolve) => waiting.push(resolve));
}

function release(): void {
  const next = waiting.shift();
  if (next === undefined) active--;
  else next(); // hand the slot over: `active` stays the same
}

/** Change the per-call time limit (tests only; not exported from the package index). Returns the previous value. */
export function setComputeTimeoutMs(ms: number): number {
  const prev = timeoutMs;
  timeoutMs = ms;
  return prev;
}

type WorkerThreads = typeof import("node:worker_threads");

function workerThreads(): WorkerThreads | undefined {
  const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process;
  try {
    return proc?.getBuiltinModule?.("node:worker_threads") as WorkerThreads | undefined;
  } catch {
    return undefined;
  }
}

const workerUrl: URL | undefined = (() => {
  if (!import.meta.url.startsWith("file:")) return undefined;
  const ext = import.meta.url.endsWith(".ts") ? "ts" : "js";
  return new URL(`./worker.${ext}`, import.meta.url);
})();

let workerUrlOverride: URL | undefined;

interface WorkerReply {
  ok: boolean;
  value?: unknown;
  message?: string;
}

export async function runCompute(req: Request): Promise<unknown> {
  validate(req); // static guards first: cheap, and no worker for input that is refused anyway
  const url = workerUrlOverride ?? workerUrl;
  const wt = url === undefined ? undefined : workerThreads();
  if (wt === undefined || url === undefined) return compute(req);
  await acquire();
  try {
    const out = await runInWorker(wt, url, req);
    if (out === UNAVAILABLE) return compute(req);
    return out;
  } finally {
    release();
  }
}

const UNAVAILABLE = Symbol("worker unavailable");

function runInWorker(wt: WorkerThreads, url: URL, req: Request): Promise<unknown> {
  const limit = timeoutMs;
  return new Promise((resolve, reject) => {
    let settled = false;
    let worker: InstanceType<WorkerThreads["Worker"]>;
    try {
      worker = new wt.Worker(url, { workerData: req, resourceLimits: { maxOldGenerationSizeMb: WORKER_MEMORY_MB, maxYoungGenerationSizeMb: 32 } });
    } catch {
      resolve(UNAVAILABLE);
      return;
    }
    const finish = (fn: () => void): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      void worker.terminate();
      fn();
    };
    const timer = setTimeout(
      () => finish(() => reject(new Error(`computation stopped after ${limit} ms: the input passed the size checks but is too expensive to compute; simplify it or lower the order`))),
      limit,
    );
    worker.once("message", (m: WorkerReply) => finish(() => (m.ok ? resolve(m.value) : reject(new Error(m.message)))));
    worker.once("error", (e: Error & { code?: string }) =>
      finish(() => {
        if (e.code === "ERR_WORKER_OUT_OF_MEMORY") {
          reject(new Error(`computation stopped: it needed more than ${WORKER_MEMORY_MB} MB; simplify the input or lower the order`));
        } else if ((e.code !== undefined && START_FAILURES.has(e.code)) || isBundlerResolveError(e)) {
          resolve(UNAVAILABLE);
        } else {
          reject(new Error("the computation failed unexpectedly; simplify the input or lower the order"));
        }
      }),
    );
    worker.once("exit", (code) => finish(() => reject(new Error(`computation worker exited unexpectedly (code ${code})`))));
  });
}

/** Tests only: point the sandbox at another worker module (for example a missing one, to exercise the fallback). */
export function setWorkerUrlForTests(url: URL | undefined): URL | undefined {
  const prev = workerUrlOverride;
  workerUrlOverride = url;
  return prev;
}
