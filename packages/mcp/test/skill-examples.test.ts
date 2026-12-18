/**
 * The examples and error strings quoted in the bundled skills, run against the real server. If a skill quotes
 * behaviour the server does not have, this fails (earlier skills drifted from the code; this keeps them honest).
 */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Client } from "@modelcontextprotocol/client";
import { InMemoryTransport } from "@modelcontextprotocol/server";
import { buildServer } from "../src/index.ts";

type Case = [tool: string, args: Record<string, unknown>, expected: unknown];
/** expected: a string = exact error text prefix (isError); an object = deep-equal subset of the parsed result. */
const cases: Case[] = [
  ["linalg_solve", { a: [[2, 1], [4, 3]], b: [5, 9] }, { x: [3, -1], residualNorm: 0 }],
  ["linalg_solve", { a: [[3]], b: [1] }, { x: [0.3333333333333333] }],
  ["linalg_solve", { a: [[1, 2, 3], [4, 5, 6]], b: [1, 2] }, "Error: a must be square, got 2 x 3"],
  ["linalg_solve", { a: [[1, 0], [0, 1]], b: [1, 2, 3] }, "Error: b must have 2 entries (one per row of a), got 3"],
  ["linalg_solve", { a: [[1, 2], [2, 4]], b: [1, 2] }, "Error: a is singular or too ill-conditioned (smallest pivot 0.00e+0 is not above 1e-10 times the largest entry)"],
  ["linalg_solve", { a: [[1, 0], [0, 1e-11]], b: [1, 1] }, "Error: a is singular or too ill-conditioned"],
  ["linalg_solve", { a: [[1, 0], [0, 1e-9]], b: [1, 1] }, { x: [1, 999999999.9999999] }],
  ["linalg_solve", { a: [[1e-20, 0], [0, 2e-20]], b: [1e-20, 1e-20] }, { x: [1, 0.5] }],
  ["linalg_ops", { op: "det", a: [[1, 2], [3, 4]] }, { value: -2 }],
  ["linalg_ops", { op: "det", a: [[1, 2], [2, 4]] }, { value: 0 }],
  ["linalg_ops", { op: "rank", a: [[1, 2], [2, 4]] }, { rank: 1 }],
  ["linalg_ops", { op: "rank", a: [[1, 2, 3], [4, 5, 6]] }, { rank: 2 }],
  ["linalg_ops", { op: "inv", a: [[4, 7], [2, 6]] }, { inverse: [[0.6000000000000001, -0.7000000000000001], [-0.2, 0.4]] }],
  ["linalg_ops", { op: "inv", a: [[0, 0], [0, 0]] }, "Error: a is singular or too ill-conditioned (every entry is zero)"],
  ["linalg_ops", { op: "matmul", a: [[1, 2], [3, 4]], b: [[5, 6], [7, 8]] }, { shape: [2, 2], result: [[19, 22], [43, 50]] }],
  ["linalg_ops", { op: "matmul", a: [[1, 2]], b: [[1, 2]] }, "Error: matmul needs a's column count to equal b's row count, got 2 and 1"],
  ["linalg_ops", { op: "matmul", a: [[1]] }, "Error: matmul requires b"],
  ["symbolic_limit", { expression: "sin(x)/x", point: 0 }, { value: 1 }],
  ["symbolic_limit", { expression: "(x^2-1)/(x-1)", point: 1 }, { value: 2 }],
  ["symbolic_limit", { expression: "(2*x+1)/(x-3)", point: "inf" }, { value: 2 }],
  ["symbolic_limit", { expression: "abs(x)/x", point: 0 }, 'Error: the one-sided limits differ (left = -1, right = 1), so the two-sided limit does not exist; ask for direction "left" or "right"'],
  ["symbolic_limit", { expression: "1/x", point: 0 }, "Error: the one-sided limits differ (left = -10000, right = 10000)"],
  ["symbolic_limit", { expression: "1/x", point: 0, direction: "right" }, { value: 1000000 }],
  ["symbolic_limit", { expression: "1/x^2", point: 0 }, { value: null }],
  ["symbolic_limit", { expression: "a*x", point: 0 }, { value: null }],
  ["symbolic_taylor", { expression: "exp(x)" }, { text: "1 + x + x^2/2 + x^3/6 + x^4/24" }],
  ["symbolic_taylor", { expression: "ln(x)", center: 1, order: 3 }, { text: "x - 1 - (x - 1)^2/2 + (x - 1)^3/3" }],
  ["symbolic_taylor", { expression: "sqrt(1+x)", order: 4 }, { text: "1 + x/2 - x^2/8 + x^3/16 - 0.0390625*x^4" }],
  ["symbolic_taylor", { expression: "sin(x)*exp(x)/(1+x)", order: 6 }, "Error: the derivative of order 6 has 17303 nodes (the limit is 10000); this expression only supports orders up to 5 here"],
  ["symbolic_taylor", { expression: "ln(x)", order: 3 }, "Error: the series has a non-finite coefficient at order 0"],
  ["symbolic_expand", { expression: "(x+1)^2*(x-1)" }, { text: "x^3 + x^2 - x - 1" }],
  ["symbolic_expand", { expression: "(a+b)^3" }, { text: "a^3 + 3*(a^2*b) + 3*(a*b^2) + b^3" }],
  ["symbolic_expand", { expression: "(x+1)^9" }, { text: "(x + 1)^9" }],
  ["symbolic_expand", { expression: "sin((x+1)^2)" }, { text: "sin(x^2 + 2*x + 1)" }],
  ["symbolic_expand", { expression: "(a+b+c+d+f+g)^8" }, "Error: expanding this would produce about 1.3e+3 terms, over the 300 limit; expand it in smaller pieces"],
  ["symbolic_factor", { expression: "x^3-6*x^2+11*x-6" }, { text: "(x - 1)*(x - 2)*(x - 3)" }],
  ["symbolic_factor", { expression: "x^2-1" }, { text: "(x - 1)*(x + 1)" }],
  ["symbolic_factor", { expression: "2*x^2+4*x" }, { text: "2*(x*(x + 2))" }],
  ["symbolic_factor", { expression: "x^3+x+1" }, { text: "1 + x + x^3" }],
  ["symbolic_factor", { expression: "x^2*y-y" }, { text: "x^2*y - y" }],
  ["symbolic_substitute", { expression: "x^2+y", variable: "x", replacement: "y+1" }, { text: "(y + 1)^2 + y" }],
  ["symbolic_substitute", { expression: "x^2+y", variable: "x", replacement: "3" }, { text: "9 + y" }],
  ["symbolic_expand", { expression: "(y + 1)^2 + y" }, { text: "y^2 + 3*y + 1" }],
  ["symbolic_solve_system", { equations: ["2*x + y = 5", "x - y = 1"], variables: ["x", "y"] }, { solution: { x: 2, y: 1 } }],
  ["symbolic_solve_system", { equations: ["x*y=5", "x-y=1"], variables: ["x", "y"] }, 'Error: solveSystem: equation 0 ("x*y - 5") is not linear in [x, y].'],
  ["symbolic_solve_system", { equations: ["x+y=5", "2*x+2*y=10"], variables: ["x", "y"] }, "Error: solveSystem: the system is singular (rank 1 < 2 variables) and has no unique solution."],
  ["symbolic_solve_system", { equations: ["x+y=5"], variables: ["x", "y"] }, "Error: solveSystem: expected 2 equations for 2 variables, got 1."],
  ["symbolic_solve_system", { equations: ["x+a=5", "x-y=1"], variables: ["x", "y"] }, 'Error: solveSystem: equation 0 ("x + a - 5") is not linear in [x, y].'],
  ["symbolic_solve_system", { equations: ["x+y=5", "x-y=1"], variables: ["x", "x"] }, "Error: variables must be distinct"],
  // added with the review fixes
  ["linalg_solve", { a: [[1, 1], [1e-12, -1e-12]], b: [2, 0] }, "Error: a is singular or too ill-conditioned"],
  ["linalg_solve", { a: [[1, 1], [1, -1]], b: [2, 0] }, { x: [1, 1] }],
  ["symbolic_limit", { expression: "sqrt(x)", point: 0, direction: "right" }, { value: 0.001 }],
  ["symbolic_limit", { expression: "x*sin(1/x)", point: 0 }, { value: null }],
  ["symbolic_limit", { expression: "(1+1/x)^x", point: "inf" }, { value: null }],
  ["symbolic_limit", { expression: "cos(1/x)", point: 0, direction: "right" }, "Error: the expression oscillates as x approaches 0 from the right"],
  ["symbolic_limit", { expression: "(exp(x^2)-1-x^2-x^4/2)/x^6", point: 0, direction: "right" }, "Error: the numerical limit ("],
  ["symbolic_taylor", { expression: "abs(x)", center: 0, order: 2 }, "Error: the expression is not smooth at x = 0: its derivative of order 1 is -1 just left of the center and 1 just right of it"],
  ["symbolic_taylor", { expression: "abs(x)", center: 1, order: 2 }, { text: "x" }],
  ["symbolic_taylor", { expression: "y*x^2", order: 2 }, "Error: the expression also contains y"],
  // pre-existing claims the skills still make
  ["symbolic_evaluate", { expression: "x+y", variables: { x: 1 } }, { value: null }],
  ["symbolic_simplify", { expression: "(x+1)^2" }, { text: "(x + 1)^2" }],
  ["symbolic_solve", { expression: "x^7 - 1" }, 'Error: solve: expression is not a polynomial in "x" of degree ≤ 6.'],
  ["symbolic_integrate", { expression: "exp(x^2)" }, "Error: This expression cannot be integrated by the elementary rules implemented."],
  ["tensor_pipeline", { data: [[0, -1, 2]], ops: [{ op: "log" }] }, { shape: [1, 3], result: [[null, null, 0.6931471805599453]] }],
  ["tensor_pipeline", { data: [[1, 2], [3, 4]], ops: [{ op: "sum", axis: 1 }] }, { shape: [2], result: [3, 7] }],
];

test("every example and error string quoted in the skills is what the server returns", async () => {
  const server = buildServer();
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(b);
  const client = new Client({ name: "t", version: "0" });
  await client.connect(a);
  for (const [tool, args, expected] of cases) {
    const r = (await client.callTool({ name: tool, arguments: args })) as { content: Array<{ text: string }>; isError?: boolean };
    const text = r.content[0]?.text ?? "";
    const label = `${tool} ${JSON.stringify(args)}`;
    if (typeof expected === "string") {
      assert.equal(r.isError, true, label);
      assert.ok(text.startsWith(expected), `${label}: got ${text}`);
    } else {
      assert.ok(!r.isError, `${label}: ${text}`);
      const got = JSON.parse(text) as Record<string, unknown>;
      for (const [k, v] of Object.entries(expected as Record<string, unknown>)) assert.deepEqual(got[k], v, `${label}: ${k}`);
    }
  }
  await client.close();
});
