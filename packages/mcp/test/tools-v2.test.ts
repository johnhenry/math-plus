/**
 * Issue: more tools for @johnhenry/math-plus-mcp 0.3.0. Written before the implementation (TDD).
 *
 * Covers: linalg_solve validation (squareness, b length, singular / ill-conditioned, residual norm), the six new
 * symbolic tools plus linalg_ops, the guards that stop hostile input from hanging the server, MCP annotations,
 * structuredContent / outputSchema, and the server version coming from package.json.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Client } from "@modelcontextprotocol/client";
import { InMemoryTransport, McpServer } from "@modelcontextprotocol/server";
import { buildServer, registerMathTools } from "../src/index.ts";

interface Res {
  content: Array<{ type: string; text: string }>;
  structuredContent?: any;
  isError?: boolean;
}

async function connect(server: McpServer = buildServer()): Promise<Client> {
  const [ct, st] = InMemoryTransport.createLinkedPair();
  await server.connect(st);
  const client = new Client({ name: "test-client", version: "0.0.0" });
  await client.connect(ct);
  return client;
}

async function call(client: Client, name: string, args: Record<string, unknown>): Promise<{ raw: Res; json: any; text: string }> {
  const raw = (await client.callTool({ name, arguments: args })) as Res;
  const text = raw.content[0]?.text ?? "";
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    json = text;
  }
  return { raw, json, text };
}

const NEW_TOOLS = [
  "linalg_ops",
  "symbolic_expand",
  "symbolic_factor",
  "symbolic_limit",
  "symbolic_solve_system",
  "symbolic_substitute",
  "symbolic_taylor",
];
const OLD_TOOLS = [
  "linalg_solve",
  "stats_summary",
  "symbolic_differentiate",
  "symbolic_evaluate",
  "symbolic_integrate",
  "symbolic_parse",
  "symbolic_simplify",
  "symbolic_solve",
  "tensor_pipeline",
];

/** Evaluate `expression` through the server (so two forms can be compared numerically). */
async function evalAt(client: Client, expression: string, variables: Record<string, number>): Promise<number> {
  const { json } = await call(client, "symbolic_evaluate", { expression, variables });
  return json.value;
}

// ---- tool list, annotations, structured output, version ---------------------------------------

test("lists the 9 original tools plus the 7 new ones", async () => {
  const client = await connect();
  const names = (await client.listTools()).tools.map((t) => t.name).sort();
  assert.deepEqual(names, [...OLD_TOOLS, ...NEW_TOOLS].sort());
  await client.close();
});

test("registerMathTools registers all 16 tools on a foreign server", async () => {
  const foreign = new McpServer({ name: "someone-else", version: "9.9.9" });
  registerMathTools(foreign);
  const client = await connect(foreign);
  assert.equal((await client.listTools()).tools.length, 16);
  assert.equal(client.getServerVersion()?.version, "9.9.9");
  await client.close();
});

test("every tool is annotated pure: read-only, idempotent, non-destructive, closed-world", async () => {
  const client = await connect();
  for (const t of (await client.listTools()).tools) {
    assert.equal(t.annotations?.readOnlyHint, true, `${t.name} readOnlyHint`);
    assert.equal(t.annotations?.idempotentHint, true, `${t.name} idempotentHint`);
    assert.equal(t.annotations?.destructiveHint, false, `${t.name} destructiveHint`);
    assert.equal(t.annotations?.openWorldHint, false, `${t.name} openWorldHint`);
  }
  await client.close();
});

test("successful results carry structuredContent equal to the parsed text content", async () => {
  const client = await connect();
  const cases: Array<[string, Record<string, unknown>]> = [
    ["symbolic_parse", { expression: "x^2 + sin(y)*3" }],
    ["symbolic_simplify", { expression: "x + x" }],
    ["symbolic_integrate", { expression: "2*x", lower: 0, upper: 3 }],
    ["symbolic_evaluate", { expression: "x^2", variables: { x: 3 } }],
    ["linalg_solve", { a: [[2, 1], [4, 3]], b: [5, 9] }],
    ["tensor_pipeline", { data: [[1, 2], [3, 4]], ops: [{ op: "sum", axis: 0 }] }],
    ["stats_summary", { values: [1, 2, 3] }],
    ["symbolic_taylor", { expression: "exp(x)", order: 3 }],
  ];
  for (const [name, args] of cases) {
    const { raw, json } = await call(client, name, args);
    assert.ok(!raw.isError, `${name}: ${raw.content[0]?.text}`);
    assert.deepEqual(raw.structuredContent, json, `${name} structuredContent`);
  }
  await client.close();
});

test("outputSchema is declared where the shape is stable and matches real results", async () => {
  const client = await connect();
  const tools = new Map((await client.listTools()).tools.map((t) => [t.name, t]));
  for (const n of ["symbolic_parse", "symbolic_simplify", "symbolic_differentiate", "symbolic_solve", "symbolic_evaluate", "linalg_solve", "stats_summary", "symbolic_taylor", "symbolic_expand", "symbolic_factor", "symbolic_substitute", "symbolic_limit", "symbolic_solve_system"]) {
    assert.equal((tools.get(n)?.outputSchema as any)?.type, "object", `${n} outputSchema`);
  }
  assert.ok((tools.get("linalg_solve")?.outputSchema as any).properties.residualNorm, "linalg_solve outputSchema names residualNorm");
  await client.close();
});

test("non-finite numbers come out as null in text and structuredContent alike (the package convention)", async () => {
  const client = await connect();
  const { raw, json } = await call(client, "symbolic_evaluate", { expression: "1/0", variables: {} });
  assert.equal(json.value, null);
  assert.equal(raw.structuredContent.value, null);
  await client.close();
});

test("the server version comes from package.json, not a hardcoded 0.0.0", async () => {
  const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  const client = await connect();
  assert.equal(client.getServerVersion()?.version, pkg.version);
  assert.notEqual(pkg.version, "0.0.0");
  await client.close();
});

// ---- linalg_solve validation ---------------------------------------------------------------------

test("linalg_solve returns x plus a tiny residualNorm for a well-posed system", async () => {
  const client = await connect();
  const { raw, json } = await call(client, "linalg_solve", { a: [[2, 1], [4, 3]], b: [5, 9] });
  assert.ok(!raw.isError);
  assert.deepEqual(json.x, [3, -1]);
  assert.equal(typeof json.residualNorm, "number");
  assert.ok(json.residualNorm < 1e-12);
  await client.close();
});

test("linalg_solve rejects a non-square matrix", async () => {
  const client = await connect();
  const { raw, text } = await call(client, "linalg_solve", { a: [[1, 2, 3], [4, 5, 6]], b: [1, 2] });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: a must be square, got 2 x 3/);
  await client.close();
});

test("linalg_solve rejects a b whose length does not match", async () => {
  const client = await connect();
  const { raw, text } = await call(client, "linalg_solve", { a: [[1, 0], [0, 1]], b: [1, 2, 3] });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: b must have 2 entries \(one per row of a\), got 3/);
  await client.close();
});

test("linalg_solve rejects empty input", async () => {
  const client = await connect();
  const { raw, text } = await call(client, "linalg_solve", { a: [], b: [] });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: a must be a non-empty 2-D array/);
  await client.close();
});

test("linalg_solve rejects singular matrices (exact and numerically so) with a clear message", async () => {
  const client = await connect();
  for (const a of [
    [[1, 2], [2, 4]],
    [[0, 0], [0, 0]],
    [[1, 2], [1, 2.0000000000000004]],
    [[1e-30, 2e-30], [2e-30, 4e-30]], // singular at a tiny scale: the test must be relative, not absolute
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
  ]) {
    const { raw, text } = await call(client, "linalg_solve", { a, b: a.map(() => 1) });
    assert.equal(raw.isError, true, JSON.stringify(a));
    assert.match(text, /^Error: a is singular or too ill-conditioned/, JSON.stringify(a));
  }
  await client.close();
});

test("linalg_solve accepts a well-conditioned matrix at any scale (the tolerance is relative)", async () => {
  const client = await connect();
  for (const scale of [1e-30, 1e-13, 1, 1e13, 1e30]) {
    const { raw, json } = await call(client, "linalg_solve", { a: [[2 * scale, 1 * scale], [4 * scale, 3 * scale]], b: [5 * scale, 9 * scale] });
    assert.ok(!raw.isError, `scale ${scale}: ${raw.content[0]?.text}`);
    assert.ok(Math.abs(json.x[0] - 3) < 1e-9 && Math.abs(json.x[1] + 1) < 1e-9, `scale ${scale}: ${JSON.stringify(json.x)}`);
  }
  await client.close();
});

test("linalg_solve still rejects ragged rows and oversized b, with the pre-existing messages", async () => {
  const client = await connect();
  const ragged = await call(client, "linalg_solve", { a: [[1, 2], [3]], b: [1, 2] });
  assert.match(ragged.text, /^Error: a rows must all have the same length/);
  const big = await call(client, "linalg_solve", { a: [[1]], b: Array.from({ length: 1_000_001 }, () => 1) });
  assert.match(big.text, /element cap/);
  await client.close();
});

// ---- the new symbolic tools -----------------------------------------------------------------------

test("symbolic_taylor expands exp(x) about 0 and about another center", async () => {
  const client = await connect();
  const { json } = await call(client, "symbolic_taylor", { expression: "exp(x)", order: 4 });
  assert.equal(json.text, "1 + x + x^2/2 + x^3/6 + x^4/24");
  assert.equal(typeof json.latex, "string");
  const shifted = await call(client, "symbolic_taylor", { expression: "x^2", center: 1, order: 2 });
  // x^2 = 1 + 2(x-1) + (x-1)^2 exactly
  for (const x of [-1, 0, 2.5]) assert.ok(Math.abs((await evalAt(client, shifted.json.text, { x })) - x * x) < 1e-12);
  await client.close();
});

test("symbolic_taylor defaults: variable x, center 0, order 4", async () => {
  const client = await connect();
  const { json } = await call(client, "symbolic_taylor", { expression: "sin(x)" });
  assert.equal(json.text, "x - x^3/6");
  await client.close();
});

test("symbolic_taylor caps the order and rejects non-integer or negative orders", async () => {
  const client = await connect();
  for (const order of [11, 1000, -1, 1.5]) {
    const { raw } = await call(client, "symbolic_taylor", { expression: "exp(x)", order });
    assert.equal(raw.isError, true, `order ${order}`);
  }
  await client.close();
});

test("symbolic_taylor agrees with Symbolic.taylor wherever the engine's own version is sound", async () => {
  const { Symbolic } = await import("@johnhenry/math");
  const client = await connect();
  for (const [expression, order, center] of [
    ["exp(x)", 6, 0],
    ["sin(x)", 5, 0],
    ["cos(x)", 6, 0],
    ["ln(1+x)", 6, 0],
    ["1/(1-x)", 6, 0],
    ["exp(sin(x))", 6, 0],
    ["sqrt(1+x)", 4, 0],
    ["x^3 - 2*x + 5", 4, 2],
  ] as Array<[string, number, number]>) {
    const { json, raw } = await call(client, "symbolic_taylor", { expression, order, center });
    assert.ok(!raw.isError, `${expression}: ${raw.content[0]?.text}`);
    assert.equal(json.text, Symbolic.toString(Symbolic.taylor(expression, "x", center, order)), `${expression} order ${order}`);
  }
  await client.close();
});

test("symbolic_taylor is correct where Symbolic.taylor returns NaN coefficients (atan, 1/(1+x^2), sin^2*cos)", async () => {
  const client = await connect();
  for (const [expression, f] of [
    ["atan(x)", Math.atan],
    ["1/(1+x^2)", (x: number) => 1 / (1 + x * x)],
    ["sin(x)^2*cos(x)", (x: number) => Math.sin(x) ** 2 * Math.cos(x)],
  ] as Array<[string, (x: number) => number]>) {
    const { json, raw } = await call(client, "symbolic_taylor", { expression, order: 6 });
    assert.ok(!raw.isError, `${expression}: ${raw.content[0]?.text}`);
    assert.ok(!/NaN/.test(json.text), json.text);
    // the order-6 remainder is O(x^7): at x = 0.1 it is below 1e-6 of the function's scale
    assert.ok(Math.abs((await evalAt(client, json.text, { x: 0.1 })) - f(0.1)) < 1e-6, `${expression}: ${json.text}`);
  }
  await client.close();
});

test("symbolic_taylor stops when derivatives blow up, naming the highest order that works, then that order succeeds", async () => {
  const client = await connect();
  const t0 = performance.now();
  const { raw, text } = await call(client, "symbolic_taylor", { expression: "1/(1-x)", order: 10 });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: the derivative of order 8 has \d+ nodes \(the limit is 10000\); this expression only supports orders up to 7/);
  assert.ok(performance.now() - t0 < 10_000);
  const ok7 = await call(client, "symbolic_taylor", { expression: "1/(1-x)", order: 7 });
  assert.equal(ok7.json.text, "1 + x + x^2 + x^3 + x^4 + x^5 + x^6 + x^7");
  await client.close();
});

test("symbolic_expand distributes products and small integer powers", async () => {
  const client = await connect();
  const { json } = await call(client, "symbolic_expand", { expression: "(x+1)^2*(x-1)" });
  for (const x of [-2, 0.5, 3]) assert.ok(Math.abs((await evalAt(client, json.text, { x })) - (x + 1) ** 2 * (x - 1)) < 1e-9);
  assert.ok(!json.text.includes("("), `fully expanded, got ${json.text}`);
  await client.close();
});

test("symbolic_factor factors a cubic with rational roots", async () => {
  const client = await connect();
  const { json } = await call(client, "symbolic_factor", { expression: "x^3-6*x^2+11*x-6" });
  for (const x of [0, 1, 2, 3, 4.5]) assert.ok(Math.abs((await evalAt(client, json.text, { x })) - (x - 1) * (x - 2) * (x - 3)) < 1e-9);
  assert.match(json.text, /\(x - 1\)/);
  await client.close();
});

test("symbolic_substitute replaces a variable by an expression", async () => {
  const client = await connect();
  const { json } = await call(client, "symbolic_substitute", { expression: "x^2+y", variable: "x", replacement: "y+1" });
  for (const y of [-1, 0, 2]) assert.ok(Math.abs((await evalAt(client, json.text, { y })) - ((y + 1) ** 2 + y)) < 1e-12);
  await client.close();
});

test("symbolic_limit: removable singularity, sin(x)/x, one-sided limits, and limits at infinity", async () => {
  const client = await connect();
  const near = (v: number, want: number, tol = 1e-4) => Math.abs(v - want) < tol;
  assert.ok(near((await call(client, "symbolic_limit", { expression: "sin(x)/x", point: 0 })).json.value, 1));
  assert.ok(near((await call(client, "symbolic_limit", { expression: "(x^2-1)/(x-1)", point: 1 })).json.value, 2));
  assert.ok(near((await call(client, "symbolic_limit", { expression: "abs(x)/x", point: 0, direction: "right" })).json.value, 1));
  assert.ok(near((await call(client, "symbolic_limit", { expression: "abs(x)/x", point: 0, direction: "left" })).json.value, -1));
  assert.ok(near((await call(client, "symbolic_limit", { expression: "1/x", point: "inf" })).json.value, 0));
  assert.ok(near((await call(client, "symbolic_limit", { expression: "(2*x+1)/(x-3)", point: "-inf" })).json.value, 2));
  await client.close();
});

test("symbolic_limit refuses a two-sided limit whose sides disagree, naming both", async () => {
  const client = await connect();
  const { raw, text } = await call(client, "symbolic_limit", { expression: "abs(x)/x", point: 0 });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: the one-sided limits differ \(left = -1.*right = 1/);
  await client.close();
});

test("symbolic_solve_system solves a linear system, accepting 'lhs = rhs' and zero-equals forms", async () => {
  const client = await connect();
  const { json } = await call(client, "symbolic_solve_system", { equations: ["2*x + y = 5", "x - y - 1"], variables: ["x", "y"] });
  assert.ok(Math.abs(json.solution.x - 2) < 1e-12 && Math.abs(json.solution.y - 1) < 1e-12, JSON.stringify(json));
  await client.close();
});

test("symbolic_solve_system reports nonlinear, singular and mismatched systems as errors", async () => {
  const client = await connect();
  const nonlinear = await call(client, "symbolic_solve_system", { equations: ["x*y-5", "x-y-1"], variables: ["x", "y"] });
  assert.equal(nonlinear.raw.isError, true);
  assert.match(nonlinear.text, /not linear/);
  const singular = await call(client, "symbolic_solve_system", { equations: ["x+y-5", "2*x+2*y-10"], variables: ["x", "y"] });
  assert.match(singular.text, /singular/);
  const mismatch = await call(client, "symbolic_solve_system", { equations: ["x+y-5"], variables: ["x", "y"] });
  assert.equal(mismatch.raw.isError, true);
  const dup = await call(client, "symbolic_solve_system", { equations: ["x-1", "x-2"], variables: ["x", "x"] });
  assert.match(dup.text, /distinct/);
  await client.close();
});

test("malformed expressions give isError results with the parser message on every new symbolic tool", async () => {
  const client = await connect();
  const bad = "x +* 2)(";
  for (const [name, args] of [
    ["symbolic_taylor", { expression: bad }],
    ["symbolic_expand", { expression: bad }],
    ["symbolic_factor", { expression: bad }],
    ["symbolic_limit", { expression: bad, point: 0 }],
    ["symbolic_substitute", { expression: bad, variable: "x", replacement: "1" }],
    ["symbolic_substitute", { expression: "x", variable: "x", replacement: bad }],
    ["symbolic_solve_system", { equations: [bad], variables: ["x"] }],
  ] as Array<[string, Record<string, unknown>]>) {
    const { raw, text } = await call(client, name, args);
    assert.equal(raw.isError, true, name);
    assert.match(text, /^Error: /, name);
  }
  await client.close();
});

// ---- hostile input -------------------------------------------------------------------------------

test("oversized and over-nested expressions are rejected up front, fast", async () => {
  const client = await connect();
  const t0 = performance.now();
  const huge = Array.from({ length: 5000 }, (_, i) => `x${i}`).join("+"); // > the character cap
  const deep = "sin(".repeat(400) + "x" + ")".repeat(400); // 1801 characters, but deeper than the depth cap
  const wide = "x+".repeat(900) + "x"; // 1801 characters, but more nodes than the node cap
  for (const expression of [huge, deep, wide]) {
    for (const [name, extra] of [
      ["symbolic_expand", {}],
      ["symbolic_factor", {}],
      ["symbolic_taylor", { order: 2 }],
      ["symbolic_limit", { point: 0 }],
      ["symbolic_substitute", { variable: "x", replacement: "1" }],
    ] as Array<[string, Record<string, unknown>]>) {
      const { raw, text } = await call(client, name, { expression, ...extra });
      assert.equal(raw.isError, true, `${name} on ${expression.slice(0, 12)}...`);
      assert.match(text, /^Error: expression (is too (long|large|deeply nested))/, `${name}: ${text.slice(0, 80)}`);
    }
  }
  assert.ok(performance.now() - t0 < 3000, "rejections must not do the work");
  await client.close();
});

test("symbolic_expand refuses an expansion whose result would be enormous, without trying it", async () => {
  const client = await connect();
  const t0 = performance.now();
  const { raw, text } = await call(client, "symbolic_expand", { expression: "(a+b+c+d+e+f)^8*(a+b+c+d+e+f)^8" });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: expanding this would produce about .* terms, over the .* limit/);
  const nested = await call(client, "symbolic_expand", { expression: "((a+b+c)^8)^8" });
  assert.equal(nested.raw.isError, true);
  assert.ok(performance.now() - t0 < 2000);
  await client.close();
});

test("symbolic_substitute refuses a replacement that would blow the result up", async () => {
  const client = await connect();
  const rep = Array.from({ length: 400 }, (_, i) => `y${i}`).join("+");
  const e = Array.from({ length: 40 }, () => "x").join("*");
  const { raw, text } = await call(client, "symbolic_substitute", { expression: e, variable: "x", replacement: rep });
  assert.equal(raw.isError, true);
  assert.match(text, /^Error: /);
  await client.close();
});

test("sum/product with a huge iteration range cannot be smuggled into the new tools", async () => {
  const client = await connect();
  const t0 = performance.now();
  for (const [name, args] of [
    ["symbolic_limit", { expression: "sum(k,1,300000000,k)*x", point: 0 }],
    ["symbolic_taylor", { expression: "sum(k,1,300000000,k)*x", order: 2 }],
    ["symbolic_substitute", { expression: "sum(k,1,300000000,k)*x", variable: "x", replacement: "1" }],
    ["symbolic_expand", { expression: "sum(k,1,300000000,k)*x" }],
  ] as Array<[string, Record<string, unknown>]>) {
    const { raw, text } = await call(client, name, args);
    assert.equal(raw.isError, true, name);
    assert.match(text, /^Error: .*(sum|product)/, name);
  }
  assert.ok(performance.now() - t0 < 2000);
  await client.close();
});

test("a computation that passes the static caps but is still too expensive is stopped by the time limit", async () => {
  const sandbox = await import("../src/sandbox.ts");
  const client = await connect();
  const prev = sandbox.setComputeTimeoutMs(300);
  try {
    const t0 = performance.now();
    // L'Hopital on this takes about 4 s when unguarded (it differentiates without simplifying); the cap forces the cutoff.
    const { raw, text } = await call(client, "symbolic_limit", { expression: "(tan(sin(x))-sin(tan(x)))/x^7", point: 0 });
    assert.equal(raw.isError, true);
    assert.match(text, /^Error: computation stopped after 300 ms/);
    assert.ok(performance.now() - t0 < 3000, "terminated promptly");
    // and the server is still healthy afterwards
    sandbox.setComputeTimeoutMs(prev);
    const after = await call(client, "symbolic_taylor", { expression: "exp(x)", order: 2 });
    assert.ok(!after.raw.isError);
  } finally {
    sandbox.setComputeTimeoutMs(prev);
  }
  await client.close();
});

// ---- the original symbolic tools run in the sandbox too (issue #199) --------------------------------

/** `x^x^...^x` with `terms` factors: small text, but the engine's work grows far faster than its size. */
const tower = (terms: number): string => Array.from({ length: terms }, () => "x").join("^");

test("simplify, differentiate, integrate and solve are stopped by the time limit and never block the server", async () => {
  const sandbox = await import("../src/sandbox.ts");
  const client = await connect();
  const prev = sandbox.setComputeTimeoutMs(1000);
  try {
    // simplify handles a tower in under a millisecond; it is checked below with a limit no worker can meet.
    const slow: Array<[string, Record<string, unknown>]> = [
      ["symbolic_differentiate", { expression: tower(400) }],
      ["symbolic_integrate", { expression: tower(400) }],
      ["symbolic_solve", { expression: `${tower(400)} = 2` }],
    ];
    for (const [name, args] of slow) {
      const t0 = performance.now();
      let done = false;
      const pending = call(client, name, args).finally(() => {
        done = true;
      });
      // answered on the main thread while the expensive call is still running
      const quick = await call(client, "symbolic_evaluate", { expression: "x+1", variables: { x: 1 } });
      assert.equal(quick.json.value, 2);
      assert.equal(done, false, `${name}: the quick call was answered first`);
      const { raw, text } = await pending;
      const ms = performance.now() - t0;
      assert.equal(raw.isError, true, name);
      assert.match(text, /^Error: computation stopped after 1000 ms/, name);
      assert.ok(ms < 10_000, `${name}: terminated after ${ms} ms`);
    }
    sandbox.setComputeTimeoutMs(1);
    const { raw, text } = await call(client, "symbolic_simplify", { expression: "x + x" });
    assert.equal(raw.isError, true, "simplify goes through the sandbox as well");
    assert.match(text, /^Error: computation stopped after 1 ms/);
    sandbox.setComputeTimeoutMs(prev);
    const after = await call(client, "symbolic_differentiate", { expression: "x^2" });
    assert.equal(after.json.text, "2*x");
  } finally {
    sandbox.setComputeTimeoutMs(prev);
  }
  await client.close();
});

test("the sandboxed original tools keep their results, messages and accepted inputs", async () => {
  const { Symbolic } = await import("@johnhenry/math");
  const client = await connect();
  const out = (e: Parameters<typeof Symbolic.toString>[0]) => ({ text: Symbolic.toString(e), latex: Symbolic.toLatex(e) });
  // longer than the 0.3.0 tools accept (2000 characters, 1000 nodes): these four must not gain that cap
  const long = Array.from({ length: 700 }, (_, i) => `${i + 1}*x`).join(" + ");
  assert.ok(long.length > 2000);
  assert.deepEqual((await call(client, "symbolic_simplify", { expression: long })).json, out(Symbolic.simplify(long)));
  assert.deepEqual((await call(client, "symbolic_differentiate", { expression: long })).json, out(Symbolic.differentiate(long, "x")));
  assert.deepEqual((await call(client, "symbolic_integrate", { expression: "x^2" })).json, out(Symbolic.integrate("x^2", "x")));
  assert.deepEqual((await call(client, "symbolic_integrate", { expression: "x^2", lower: 0, upper: 3 })).json, { value: Symbolic.integrateDefinite("x^2", 0, 3, "x") });
  assert.deepEqual((await call(client, "symbolic_solve", { expression: "t^2 = 4", variable: "t" })).json, { solutions: Symbolic.solve("(t^2) - (4)", "t").map(out) });

  const thrown = (fn: () => unknown): string => {
    try {
      fn();
    } catch (e) {
      return `Error: ${(e as Error).message}`;
    }
    throw new Error("expected a throw");
  };
  assert.equal((await call(client, "symbolic_simplify", { expression: "2 +" })).text, thrown(() => Symbolic.simplify("2 +")));
  assert.equal((await call(client, "symbolic_integrate", { expression: "x", lower: 0 })).text, "Error: provide both lower and upper for a definite integral, or neither");
  assert.equal((await call(client, "symbolic_solve", { expression: "x = 1 = 2" })).text, "Error: expression may contain at most one '='");
  await client.close();
});

// ---- linalg_ops ----------------------------------------------------------------------------------

test("linalg_ops: det, rank, inv and matmul on hand-checked matrices", async () => {
  const client = await connect();
  const det = await call(client, "linalg_ops", { op: "det", a: [[1, 2], [3, 4]] });
  assert.ok(Math.abs(det.json.value - -2) < 1e-12);
  const rank = await call(client, "linalg_ops", { op: "rank", a: [[1, 2], [2, 4]] });
  assert.equal(rank.json.rank, 1);
  const inv = await call(client, "linalg_ops", { op: "inv", a: [[2, 0], [0, 4]] });
  assert.deepEqual(inv.json.inverse, [[0.5, 0], [0, 0.25]]);
  const mm = await call(client, "linalg_ops", { op: "matmul", a: [[1, 2], [3, 4]], b: [[5, 6], [7, 8]] });
  assert.deepEqual(mm.json.result, [[19, 22], [43, 50]]);
  assert.deepEqual(mm.json.shape, [2, 2]);
  await client.close();
});

test("linalg_ops: rank is scale-independent, inv refuses singular input, shape errors are clear", async () => {
  const client = await connect();
  assert.equal((await call(client, "linalg_ops", { op: "rank", a: [[1e-10, 0], [0, 1e-10]] })).json.rank, 2);
  assert.equal((await call(client, "linalg_ops", { op: "rank", a: [[1e10, 0], [0, 1e10]] })).json.rank, 2);
  // Below the documented threshold of 1e-9, where `inv` refuses the matrix too.
  assert.equal((await call(client, "linalg_ops", { op: "rank", a: [[1, 1], [1, 1 + 1e-13]] })).json.rank, 1);
  const sing = await call(client, "linalg_ops", { op: "inv", a: [[1, 2], [2, 4]] });
  assert.equal(sing.raw.isError, true);
  assert.match(sing.text, /^Error: a is singular or too ill-conditioned/);
  const nonsq = await call(client, "linalg_ops", { op: "det", a: [[1, 2, 3], [4, 5, 6]] });
  assert.match(nonsq.text, /^Error: a must be square, got 2 x 3/);
  const mism = await call(client, "linalg_ops", { op: "matmul", a: [[1, 2]], b: [[1, 2]] });
  assert.match(mism.text, /^Error: matmul needs a's column count to equal b's row count, got 2 and 1/);
  const missing = await call(client, "linalg_ops", { op: "matmul", a: [[1]] });
  assert.match(missing.text, /^Error: matmul requires b/);
  const big = await call(client, "linalg_ops", { op: "inv", a: Array.from({ length: 150 }, (_, i) => Array.from({ length: 150 }, (_, j) => (i === j ? 1 : 0))) });
  assert.match(big.text, /^Error: .*dimension/);
  await client.close();
});

test("compute() validates on its own, so the inline (no worker) path is as guarded as the sandboxed one", async () => {
  const { compute } = await import("../src/compute.ts");
  assert.throws(() => compute({ tool: "symbolic_expand", expression: "x+".repeat(1500) + "x" }), /expression is too long/);
  assert.throws(() => compute({ tool: "symbolic_expand", expression: "((a+b+c)^8)^8" }), /expanding this would produce/);
  assert.throws(() => compute({ tool: "symbolic_taylor", expression: "exp(x)", variable: "x", center: 0, order: 11 }), /order must be an integer from 0 to 10/);
  assert.deepEqual((compute({ tool: "symbolic_taylor", expression: "exp(x)", variable: "x", center: 0, order: 2 }) as { text: string }).text, "1 + x + x^2/2");
});

// ---- the 0.3.0 fixture ----------------------------------------------------------------------------

test("tools/list and tool results match the 0.3.0 fixture (pins the new tools and the deliberate linalg_solve changes)", async () => {
  const fixture = JSON.parse(readFileSync(new URL("./fixtures/baseline-0.3.0.json", import.meta.url), "utf8")) as {
    tools: Array<{ name: string; description: string; inputSchema: any; annotations: unknown; hasOutputSchema: boolean }>;
    results: Array<{ name: string; arguments: Record<string, unknown>; result: { content: Array<{ type: string; text: string }>; isError?: boolean } }>;
  };
  const client = await connect();
  const listed = (await client.listTools()).tools.sort((x, y) => x.name.localeCompare(y.name));
  assert.deepEqual(listed.map((t) => t.name), fixture.tools.map((t) => t.name));
  for (const [i, t] of listed.entries()) {
    const f = fixture.tools[i]!;
    assert.equal(t.description, f.description, `${t.name} description`);
    assert.deepEqual(t.inputSchema, f.inputSchema, `${t.name} inputSchema`);
    assert.deepEqual(t.annotations, f.annotations, `${t.name} annotations`);
    assert.equal(t.outputSchema !== undefined, f.hasOutputSchema, `${t.name} outputSchema presence`);
  }
  for (const f of fixture.results) {
    const r = (await client.callTool({ name: f.name, arguments: f.arguments })) as Res;
    assert.equal(Boolean(r.isError), Boolean(f.result.isError), `${f.name} ${JSON.stringify(f.arguments)}`);
    assert.deepEqual(r.content, f.result.content, `${f.name} ${JSON.stringify(f.arguments)}`);
  }
  await client.close();
});
