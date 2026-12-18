/**
 * Runs a `compute` request under a wall-clock and memory limit where the host allows it.
 *
 * The symbolic engine is synchronous and some of its operations (Taylor series, L'Hopital's rule) differentiate
 * without simplifying, so cost can grow exponentially with the input's shape and a static size cap cannot
 * predict it exactly. Where `node:worker_threads` is available and this module is loaded from a `file:` URL, the
 * request runs in a fresh worker that is terminated after {@link computeTimeoutMs} (default 5000 ms) or when it
 * exceeds {@link WORKER_MEMORY_MB} of old-space; the server itself is never blocked or killed. Elsewhere (a
 * browser bundle, JSR over https, a worker that cannot start) the request runs inline, protected only by the
 * static guards in `guards.ts`. The worker module is looked up lazily through `process.getBuiltinModule`, so
 * importing this file never pulls a Node builtin into a browser bundle.
 */
import { compute, validate, type Request } from "./compute.ts";

/** Old-space limit for one worker. Large enough for the biggest accepted expansion, small enough to be cheap to lose. */
const WORKER_MEMORY_MB = 256;
let timeoutMs = 5_000;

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

interface WorkerReply {
  ok: boolean;
  value?: unknown;
  message?: string;
}

export async function runCompute(req: Request): Promise<unknown> {
  validate(req); // static guards first: cheap, and no worker for input that is refused anyway
  const wt = workerUrl === undefined ? undefined : workerThreads();
  if (wt === undefined || workerUrl === undefined) return compute(req);
  const limit = timeoutMs;
  return new Promise((resolve, reject) => {
    let settled = false;
    const worker = new wt.Worker(workerUrl, {
      workerData: req,
      resourceLimits: { maxOldGenerationSizeMb: WORKER_MEMORY_MB, maxYoungGenerationSizeMb: 32 },
    });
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
      finish(() =>
        reject(e.code === "ERR_WORKER_OUT_OF_MEMORY" ? new Error(`computation stopped: it needed more than ${WORKER_MEMORY_MB} MB; simplify the input or lower the order`) : e),
      ),
    );
    worker.once("exit", (code) => finish(() => reject(new Error(`computation worker exited unexpectedly (code ${code})`))));
  });
}
