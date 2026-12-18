/**
 * The pure compute step of the tools added in 0.3.0: plain JSON in, plain JSON out, no MCP types. It runs in a
 * worker thread (see `sandbox.ts`) when one is available and inline otherwise; both paths apply the same static
 * guards first (`validate`), so the guarantees do not depend on which one ran.
 */
import { Symbolic } from "@johnhenry/math";
import type { Expr } from "./guards.ts";
import { Tensor } from "@johnhenry/math-plus-tensor-core";
import {
  MAX_EXPAND_TERMS,
  MAX_LINALG_DIM,
  MAX_SUBST_NODES,
  MAX_SYSTEM_SIZE,
  MAX_TAYLOR_NODES,
  MAX_TAYLOR_ORDER,
  checkExpression,
  estimateExpandedTerms,
  measure,
} from "./guards.ts";
import { assertNonsingular, determinant, inverse, numericalRank, powerOfTwoScale, requireSquare, scaled } from "./linalg.ts";

export type Request =
  | { tool: "symbolic_limit"; expression: string; variable: string; point: number | "inf" | "-inf"; direction: "left" | "right" | "both" }
  | { tool: "symbolic_taylor"; expression: string; variable: string; center: number; order: number }
  | { tool: "symbolic_expand"; expression: string }
  | { tool: "symbolic_factor"; expression: string; variable: string }
  | { tool: "symbolic_substitute"; expression: string; variable: string; replacement: string }
  | { tool: "symbolic_solve_system"; equations: string[]; variables: string[] }
  | { tool: "linalg_ops"; op: "det" | "inv" | "rank" | "matmul"; a: number[][]; b?: number[][] };

/** Accept either the family's zero-equals convention or an explicit `lhs = rhs` (same rule as `symbolic_solve`). */
export function asZeroEquals(expression: string): string {
  const parts = expression.split("=");
  if (parts.length === 1) return expression;
  if (parts.length === 2) return `(${parts[0]}) - (${parts[1]})`;
  throw new Error("expression may contain at most one '='");
}

function exprOut(expr: Parameters<typeof Symbolic.toString>[0]): { text: string; latex: string } {
  return { text: Symbolic.toString(expr), latex: Symbolic.toLatex(expr) };
}

function rectangular(rows: number[][], what: string): void {
  const cols = rows[0]?.length ?? 0;
  if (rows.length === 0 || cols === 0) throw new Error(`${what} must be a non-empty 2-D array`);
  if (rows.some((r) => r.length !== cols)) throw new Error(`${what} rows must all have the same length`);
  if (rows.length > MAX_LINALG_DIM || cols > MAX_LINALG_DIM) {
    throw new Error(`${what} is ${rows.length} x ${cols}; the largest accepted dimension is ${MAX_LINALG_DIM}`);
  }
}

/** The static checks for a request. Throws a plain Error with the user-facing message. Cheap; safe on the main thread. */
export function validate(req: Request): void {
  switch (req.tool) {
    case "symbolic_limit":
    case "symbolic_taylor":
    case "symbolic_factor":
      checkExpression(req.expression);
      if (req.tool === "symbolic_taylor" && !(Number.isInteger(req.order) && req.order >= 0 && req.order <= MAX_TAYLOR_ORDER)) {
        throw new Error(`order must be an integer from 0 to ${MAX_TAYLOR_ORDER}`);
      }
      return;
    case "symbolic_expand": {
      const { expr } = checkExpression(req.expression);
      const terms = estimateExpandedTerms(expr);
      if (terms > MAX_EXPAND_TERMS) {
        throw new Error(`expanding this would produce about ${terms.toExponential(1)} terms, over the ${MAX_EXPAND_TERMS} limit; expand it in smaller pieces`);
      }
      return;
    }
    case "symbolic_substitute": {
      const { stats } = checkExpression(req.expression);
      const rep = checkExpression(req.replacement, "replacement");
      const uses = stats.varCount.get(req.variable) ?? 0;
      const nodes = stats.nodes + uses * rep.stats.nodes;
      if (nodes > MAX_SUBST_NODES) {
        throw new Error(`substituting would create about ${nodes} nodes (${uses} occurrences of ${req.variable} times a ${rep.stats.nodes}-node replacement), over the ${MAX_SUBST_NODES} limit`);
      }
      return;
    }
    case "symbolic_solve_system": {
      const { equations, variables } = req;
      if (equations.length === 0 || variables.length === 0) throw new Error("provide at least one equation and one variable");
      if (equations.length > MAX_SYSTEM_SIZE || variables.length > MAX_SYSTEM_SIZE) {
        throw new Error(`at most ${MAX_SYSTEM_SIZE} equations and variables are accepted`);
      }
      if (new Set(variables).size !== variables.length) throw new Error("variables must be distinct");
      for (const eq of equations) checkExpression(asZeroEquals(eq), "expression");
      return;
    }
    case "linalg_ops": {
      rectangular(req.a, "a");
      if (req.op === "matmul") {
        if (req.b === undefined) throw new Error("matmul requires b");
        rectangular(req.b, "b");
        if ((req.a[0] as number[]).length !== req.b.length) {
          throw new Error(`matmul needs a's column count to equal b's row count, got ${(req.a[0] as number[]).length} and ${req.b.length}`);
        }
      } else if (req.op !== "rank") {
        requireSquare(req.a);
      }
      return;
    }
  }
}

const fmt = (v: number): number => Number(v.toPrecision(6));

/** Offsets at which the two sides are sampled. Three scales, because a real jump or pole is stable (or grows) across them, while cancellation noise is erratic. */
const SIDE_STEPS = [1e-2, 1e-3, 1e-4] as const;

/**
 * Detects a two-sided limit that cannot exist, by sampling the expression itself on both sides of the point
 * (the engine's own one-sided mode steps by about 1e-6, where cancellation noise can swamp a legitimate limit, and
 * its two-sided mode answers 0 for `abs(x)/x`). Reports `{left, right}` only for a structural mismatch:
 *   - a jump: each side settles to its own finite value (stable within 5% across all three scales) and the two differ; or
 *   - a pole: the sides have opposite signs and both grow in magnitude at least 5x per scale.
 * Noise, steep-but-continuous functions and removable singularities satisfy neither, so they are left to the engine.
 */
function twoSidedMismatch(expr: Parameters<typeof Symbolic.evaluate>[0], variable: string, point: number): { left: number; right: number } | undefined {
  const at = (x: number): number => {
    try {
      return Symbolic.evaluate(expr, { [variable]: x });
    } catch {
      return NaN;
    }
  };
  const left = SIDE_STEPS.map((h) => at(point - h));
  const right = SIDE_STEPS.map((h) => at(point + h));
  if (![...left, ...right].every(Number.isFinite)) return undefined;
  const stable = (v: number[]): boolean => v.every((x) => Math.abs(x - (v[0] as number)) <= 0.05 * Math.max(1, Math.abs(v[0] as number)));
  const grows = (v: number[]): boolean => Math.abs(v[1] as number) >= 5 * Math.abs(v[0] as number) && Math.abs(v[2] as number) >= 5 * Math.abs(v[1] as number) && Math.abs(v[0] as number) >= 1;
  const [l, r] = [left[2] as number, right[2] as number];
  const jump = stable(left) && stable(right) && Math.abs(l - r) > 0.05 * Math.max(1, Math.abs(l), Math.abs(r));
  const pole = Math.sign(l) !== Math.sign(r) && grows(left) && grows(right);
  return jump || pole ? { left: l, right: r } : undefined;
}

function limit(req: Extract<Request, { tool: "symbolic_limit" }>): unknown {
  const { expr } = checkExpression(req.expression);
  if (req.point === "inf" || req.point === "-inf") {
    return { value: Symbolic.limit(expr, req.variable, req.point === "inf" ? Infinity : -Infinity) };
  }
  if (req.direction === "both") {
    const m = twoSidedMismatch(expr, req.variable, req.point);
    if (m !== undefined) {
      throw new Error(
        `the one-sided limits differ (left = ${fmt(m.left)}, right = ${fmt(m.right)}), so the two-sided limit does not exist; ask for direction "left" or "right"`,
      );
    }
  }
  return { value: Symbolic.limit(expr, req.variable, req.point, req.direction) };
}

/**
 * Taylor polynomial about `center`, built exactly as `Symbolic.taylor` builds it (coefficient f^(n)(center)/n! times
 * (x - center)^n, then `simplify`), but with the derivative loop here so each step can be checked. The engine's
 * own `taylor` differentiates without any size check, and its derivatives grow about 9x per order for rational
 * and nested expressions; it runs for seconds and then exhausts memory. Here the loop stops as soon as a
 * derivative passes {@link MAX_TAYLOR_NODES} and says which order is out of reach. The test suite asserts the
 * output equals `Symbolic.taylor`'s wherever both finish.
 */
function taylor(req: Extract<Request, { tool: "symbolic_taylor" }>): unknown {
  const { variable: v, center, order } = req;
  let term = checkExpression(req.expression).expr;
  let result: Expr = { type: "const", value: 0 };
  let factorial = 1;
  for (let n = 0; n <= order; n++) {
    if (n > 0) factorial *= n;
    const coeff = Symbolic.evaluate(term, { [v]: center });
    if (!Number.isFinite(coeff)) {
      throw new Error(
        `the series has a non-finite coefficient at order ${n} (the expression or one of its derivatives is undefined at ${v} = ${center}); try a different center or rewrite the expression`,
      );
    }
    if (coeff !== 0) {
      const power: Expr = { type: "pow", base: { type: "sub", left: { type: "var", name: v }, right: { type: "const", value: center } }, exp: { type: "const", value: n } };
      result = { type: "add", left: result, right: { type: "mul", left: { type: "const", value: coeff / factorial }, right: power } };
    }
    if (n === order) break;
    term = Symbolic.differentiate(term, v);
    const nodes = measure(term).nodes;
    if (nodes > MAX_TAYLOR_NODES) {
      throw new Error(
        `the derivative of order ${n + 1} has ${nodes} nodes (the limit is ${MAX_TAYLOR_NODES}); this expression only supports orders up to ${n} here, so ask for order ${n} or less, or simplify the expression`,
      );
    }
  }
  return exprOut(Symbolic.simplify(result));
}

function ops(req: Extract<Request, { tool: "linalg_ops" }>): unknown {
  const { a } = req;
  if (req.op === "matmul") {
    const C = tensorOf(a).matmul(tensorOf(req.b as number[][]));
    return { shape: [...C.shape], result: matrixJson(C) };
  }
  if (a.every((row) => row.every((v) => v === 0))) {
    if (req.op === "rank") return { rank: 0 };
    if (req.op === "det") return { value: 0 };
  }
  const s = powerOfTwoScale(a); // throws the singular error for an all-zero matrix (inv)
  const As = scaled(a, s);
  switch (req.op) {
    case "rank":
      return { rank: numericalRank(As) };
    case "det":
      return { value: determinant(a, s, As) };
    case "inv":
      assertNonsingular(As);
      return { inverse: inverse(As, s) };
  }
}

function tensorOf(rows: number[][]): Tensor {
  return Tensor.from(rows.flat(), { dtype: "f64" }).reshape([rows.length, rows[0]?.length ?? 0]);
}

function matrixJson(t: Tensor): number[][] {
  const [r, c] = t.shape as [number, number];
  const d = t.contiguous().data as Float64Array;
  return Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => d[i * c + j] as number));
}

/** Run a request. Validates first, so calling this directly (the inline path) is as guarded as going through the sandbox. */
export function compute(req: Request): unknown {
  validate(req);
  switch (req.tool) {
    case "symbolic_limit":
      return limit(req);
    case "symbolic_taylor":
      return taylor(req);
    case "symbolic_expand":
      return exprOut(Symbolic.expand(checkExpression(req.expression).expr));
    case "symbolic_factor":
      return exprOut(Symbolic.factor(checkExpression(req.expression).expr, req.variable));
    case "symbolic_substitute":
      return exprOut(Symbolic.substitute(checkExpression(req.expression).expr, req.variable, checkExpression(req.replacement, "replacement").expr));
    case "symbolic_solve_system":
      return { solution: Symbolic.solveSystem(req.equations.map(asZeroEquals), req.variables) };
    case "linalg_ops":
      return ops(req);
  }
}
