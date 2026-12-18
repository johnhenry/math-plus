/**
 * Regressions found reviewing the 0.3.0 tools: wrong answers the engine returned with confidence (a Taylor "series"
 * for abs(x) at 0, an oscillating limit, a 0/0 form drowned in cancellation noise), the sandbox's start-failure and
 * concurrency behaviour, and the runaway loops left in two of the original tools.
 */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Client } from "@modelcontextprotocol/client";
import { InMemoryTransport } from "@modelcontextprotocol/server";
import { buildServer } from "../src/index.ts";

async function connect(): Promise<Client> {
  const [ct, st] = InMemoryTransport.createLinkedPair();
  await buildServer().connect(st);
  const client = new Client({ name: "test-client", version: "0.0.0" });
  await client.connect(ct);
  return client;
}

async function call(client: Client, name: string, args: Record<string, unknown>): Promise<{ isError: boolean; text: string; json: any }> {
  const raw = (await client.callTool({ name, arguments: args })) as { content: Array<{ text: string }>; isError?: boolean };
  const text = raw.content[0]?.text ?? "";
  let json: unknown = text;
  try {
    json = JSON.parse(text);
  } catch {}
  return { isError: raw.isError === true, text, json };
}

// ---- symbolic_taylor ---------------------------------------------------------------------------------

test("symbolic_taylor refuses a center where a derivative jumps (abs, sign, floor) instead of returning a wrong polynomial", async () => {
  const client = await connect();
  for (const [expression, center] of [["abs(x)", 0], ["sign(x)", 0], ["floor(x)", 1], ["abs(x)", 0]] as const) {
    const r = await call(client, "symbolic_taylor", { expression, center, order: 2 });
    assert.equal(r.isError, true, `${expression} about ${center}`);
    assert.match(r.text, /^Error: the expression is not smooth at x = /, expression);
  }
  // away from the kink the same function is an ordinary polynomial
  assert.equal((await call(client, "symbolic_taylor", { expression: "abs(x)", center: 1, order: 2 })).json.text, "x");
  assert.equal((await call(client, "symbolic_taylor", { expression: "floor(x)", center: 0.5, order: 2 })).json.text, "0");
  await client.close();
});

test("symbolic_taylor does not mistake a steep or noisy smooth function for a kink", async () => {
  const client = await connect();
  for (const [expression, center, order] of [["sin(100*x)", 0, 3], ["sin(x)", 1e6, 3], ["x*exp(x^2)", 0, 8], ["exp(1000*x)", 0, 3], ["sin(100*x)", 100, 2]] as const) {
    const r = await call(client, "symbolic_taylor", { expression, center, order });
    assert.ok(!r.isError, `${expression} about ${center}: ${r.text}`);
  }
  await client.close();
});

test("symbolic_taylor names the extra variable instead of reporting a bogus non-finite coefficient", async () => {
  const client = await connect();
  const r = await call(client, "symbolic_taylor", { expression: "y*x^2", order: 2 });
  assert.equal(r.isError, true);
  assert.match(r.text, /^Error: the expression also contains y; symbolic_taylor expands in x only/);
  await client.close();
});

// ---- symbolic_limit ----------------------------------------------------------------------------------

test("symbolic_limit refuses an oscillating expression instead of returning a number from a lucky sample", async () => {
  const client = await connect();
  for (const [expression, direction] of [["cos(1/x)", "right"], ["sin(1/x)", "left"], ["sin(1/x^2)", "right"], ["cos(10/x)", "left"], ["sin(2/x)", "right"]] as const) {
    const r = await call(client, "symbolic_limit", { expression, point: 0, direction });
    assert.equal(r.isError, true, expression);
    assert.match(r.text, /^Error: the expression oscillates as x approaches 0 from the (left|right), so the limit does not exist/);
  }
  await client.close();
});

test("symbolic_limit refuses a one-sided value that the expression's own values contradict (cancellation noise)", async () => {
  const client = await connect();
  // the engine answers 8.9e19 here; the true limit is 1/6, and the expression's values settle there
  const noisy = await call(client, "symbolic_limit", { expression: "(exp(x^2)-1-x^2-x^4/2)/(x^6)", point: 0, direction: "right" });
  assert.equal(noisy.isError, true);
  assert.match(noisy.text, /^Error: the numerical limit \(.*\) disagrees with the expression's own values from the right, which settle near 0\.1667/);
  const noisy2 = await call(client, "symbolic_limit", { expression: "(cos(x)-1+x^2/2)/x^4", point: 0, direction: "right" });
  assert.equal(noisy2.isError, true);
  await client.close();
});

test("the limit cross-check leaves correct engine answers alone", async () => {
  const client = await connect();
  const cases: Array<[string, number, string, number]> = [
    ["sin(x)/x", 0, "both", 1],
    ["(1-cos(x))/x^2", 0, "both", 0.5],
    ["(exp(x)-1)/x", 0, "right", 1],
    ["(sin(x)-x)/x^3", 0, "both", -1 / 6],
    ["(tan(x)-sin(x))/x^3", 0, "both", 0.5],
    ["(exp(x)-1-x-x^2/2)/x^3", 0, "both", 1 / 6],
    ["(x^2-1)/(x-1)", 1, "left", 2],
    ["(x^3-8)/(x-2)", 2, "both", 12],
    ["(sqrt(x+4)-2)/x", 0, "both", 0.25],
    ["x^x", 0, "right", 1],
    ["atan(x)/x", 0, "both", 1],
    ["sin(300*x)/x", 0, "both", 300], // fast but convergent: wiggles at large offsets, then runs into its limit
    ["sin(500*x)/x", 0, "right", 500],
  ];
  for (const [expression, point, direction, want] of cases) {
    const r = await call(client, "symbolic_limit", { expression, point, direction });
    assert.ok(!r.isError, `${expression}: ${r.text}`);
    assert.ok(Math.abs(r.json.value - want) <= 1e-3 * Math.max(1, Math.abs(want)), `${expression}: ${r.json.value} vs ${want}`);
  }
  await client.close();
});

// ---- sandbox -----------------------------------------------------------------------------------------

test("a worker that cannot start falls back to inline compute, with no path in any message", async () => {
  const sandbox = await import("../src/sandbox.ts");
  const prev = sandbox.setWorkerUrlForTests(new URL("file:///nonexistent-dir/worker.js"));
  try {
    const r = (await sandbox.runCompute({ tool: "symbolic_expand", expression: "(x+1)^2" })) as { text: string };
    assert.equal(r.text, "x^2 + 2*x + 1");
    // an input refused by the static guards is still refused on this path
    await assert.rejects(sandbox.runCompute({ tool: "symbolic_expand", expression: "(a+b+c+d+f+g)^8" }), (e: Error) => !/nonexistent|\/home|file:/.test(e.message));
  } finally {
    sandbox.setWorkerUrlForTests(prev);
  }
});

test("many concurrent calls all complete (workers are queued, not all started at once)", async () => {
  const client = await connect();
  const results = await Promise.all(
    Array.from({ length: 24 }, (_, i) => call(client, "symbolic_expand", { expression: `(x+${i})^2` })),
  );
  results.forEach((r, i) => {
    assert.ok(!r.isError, r.text);
    assert.match(r.json.text, /^x\^2/, `call ${i}`);
  });
  await client.close();
});

// ---- the original tools: the two loops the engine runs term by term ----------------------------------

test("symbolic_evaluate and definite symbolic_integrate refuse a runaway sum/product, and leave ordinary ones alone", async () => {
  const client = await connect();
  const t0 = performance.now();
  for (const expression of ["sum(i, 1, 100000000, i)", "product(i, 1, 100000000, 1)", "sum(i, 1, 100000, sum(j, 1, 100000, i*j))"]) {
    const r = await call(client, "symbolic_evaluate", { expression });
    assert.equal(r.isError, true, expression);
    assert.match(r.text, /^Error: evaluating this would run a sum or product for about /);
  }
  const viaVariable = await call(client, "symbolic_evaluate", { expression: "sum(i, 1, n, i)", variables: { n: 1e9 } });
  assert.equal(viaVariable.isError, true);
  const integral = await call(client, "symbolic_integrate", { expression: "sum(i, 1, 100000, i*x)", lower: 0, upper: 1 });
  assert.equal(integral.isError, true);
  assert.match(integral.text, /^Error: integrating this would run a sum or product/);
  assert.ok(performance.now() - t0 < 3000, "refused up front");
  // ordinary use is untouched, and a symbolic sum is still simplified (never iterated)
  assert.equal((await call(client, "symbolic_evaluate", { expression: "sum(i, 1, 1000000, i)" })).json.value, 500000500000);
  assert.equal((await call(client, "symbolic_evaluate", { expression: "sum(i, 1, n, i)", variables: { n: 100 } })).json.value, 5050);
  assert.equal((await call(client, "symbolic_integrate", { expression: "sum(i, 1, 10, i*x)", lower: 0, upper: 1 })).json.value, 27.5);
  assert.ok(!(await call(client, "symbolic_simplify", { expression: "sum(i, 1, n, i)" })).isError);
  await client.close();
});

test("linalg_solve refuses a system too large for the main thread, up front", async () => {
  const client = await connect();
  const n = 501;
  const a = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  const t0 = performance.now();
  const r = await call(client, "linalg_solve", { a, b: Array(n).fill(1) });
  assert.equal(r.isError, true);
  assert.equal(r.text, "Error: a is 501 x 501; linalg_solve accepts at most 500 x 500");
  assert.ok(performance.now() - t0 < 2000);
  await client.close();
});
