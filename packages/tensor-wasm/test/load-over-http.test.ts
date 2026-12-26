/** Issue #301: the module and its .wasm files served over http, as JSR does for Deno. */
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import * as nodeModule from "node:module";
import type { AddressInfo } from "node:net";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);

const PACKAGE = new URL("../", import.meta.url);
// Node does not import from http: these hooks answer for our server's modules only. Bun has no such hooks.
const registerHooks = process.versions.bun ? undefined : nodeModule.registerHooks;

test("Kernels.load() fetches the kernels when the module has an http URL", async (t) => {
  if (registerHooks === undefined) return t.skip("Bun has no module hooks");
  const requests: string[] = [];
  let missing = "";
  const server = createServer((request, response) => {
    requests.push(request.url!);
    if (missing !== "" && request.url!.endsWith(missing)) return void response.writeHead(404).end("not found");
    response.end(readFileSync(new URL(`.${request.url}`, PACKAGE)));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/`;
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (specifier.startsWith(base)) return { url: specifier, shortCircuit: true };
      return next(specifier, context.parentURL?.startsWith(base) ? { ...context, parentURL: import.meta.url } : context);
    },
    load(url, context, next) {
      if (!url.startsWith(base)) return next(url, context);
      return { format: "module-typescript", source: readFileSync(new URL(url.slice(base.length), PACKAGE)), shortCircuit: true };
    },
  });
  try {
    const { Kernels } = (await import(`${base}src/index.ts`)) as typeof import("../src/index.ts");
    const kernels = await Kernels.load();
    assert.deepEqual(requests, ["/wasm/tensor_wasm_kernels.wasm", "/wasm/tensor_wasm_kernels_simd128.wasm"]);
    assert.equal(kernels.simdAvailable, true);
    const a = kernels.fromArray(new Float32Array([1, 2, 3, 4, 5]), [5]);
    const out = kernels.zeros([5]);
    kernels.addInto(out, a, a);
    assert.deepEqual([...out.toFloat32Array()], [2, 4, 6, 8, 10]);

    missing = "simd128.wasm";
    assert.equal((await Kernels.load()).simdAvailable, false);
    missing = "kernels.wasm";
    await assert.rejects(Kernels.load(), /could not load http:.*tensor_wasm_kernels\.wasm: HTTP 404/);
  } finally {
    hooks.deregister();
    server.closeAllConnections();
    server.close();
  }
});
