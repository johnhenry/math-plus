/** Worker-thread entry for `sandbox.ts`: runs one request and posts back `{ok, value}` or `{ok:false, message}`. */
import { parentPort, workerData } from "node:worker_threads";
import { compute, type Request } from "./compute.ts";

try {
  parentPort?.postMessage({ ok: true, value: compute(workerData as Request) });
} catch (e) {
  parentPort?.postMessage({ ok: false, message: e instanceof Error ? e.message : String(e) });
}
