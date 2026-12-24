/**
 * The pure compute step of the sandboxed tools: the seven added in 0.3.0 and, of the original nine, simplify,
 * differentiate, integrate and solve. Plain JSON in, plain JSON out, no MCP types. It runs in a worker thread (see
 * `sandbox.ts`) when one is available and inline otherwise; both paths apply the same static checks first
 * (`validate`). The four original tools have no size checks (their inputs are frozen by the baseline fixture), so
 * for them the worker's time and memory limit is the only bound, and there is none where no worker is available.
 */
import { Symbolic } from "@johnhenry/math";
import type { Expr } from "./guards.ts";
import { Tensor } from "@johnhenry/math-plus-tensor-core";
import {
  MAX_EXPAND_TERMS,
  MAX_INTEGRAL_WORK,
  MAX_LINALG_DIM,
  MAX_SUBST_NODES,
  MAX_SYSTEM_SIZE,
  MAX_TAYLOR_NODES,
  MAX_TAYLOR_ORDER,
  checkExpression,
  estimateExpandedTerms,
  limitWork,
  measure,
} from "./guards.ts";
import { assertNonsingular, determinant, inverse, numericalRank, powerOfTwoScale, requireSquare, scaled } from "./linalg.ts";

export type Request =
  | { tool: "symbolic_simplify"; expression: string }
  | { tool: "symbolic_differentiate"; expression: string; variable: string }
  | { tool: "symbolic_integrate"; expression: string; variable: string; lower?: number; upper?: number }
  | { tool: "symbolic_solve"; expression: string; variable: string }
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
    case "symbolic_simplify":
    case "symbolic_differentiate":
    case "symbolic_solve":
      return; // original tools: every input they accepted before is still accepted
    case "symbolic_integrate":
      if ((req.lower === undefined) !== (req.upper === undefined)) {
        throw new Error("provide both lower and upper for a definite integral, or neither");
      }
      if (req.lower !== undefined) limitWork(req.expression, MAX_INTEGRAL_WORK, "integrating");
      return;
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

/** Offsets from the point, 0.1 down to 0.001 in thirteen geometric steps. Large enough to stay above cancellation noise for the usual 0/0 forms, small enough to show where the expression is heading. */
const LADDER = Array.from({ length: 13 }, (_, k) => 0.1 * 10 ** (-k / 6));

/**
 * The expression's own values on one side of `point`, nearest last; `undefined` when any is not finite (a domain
 * edge or a pole nearby), in which case there is nothing to cross-check against.
 */
function sideValues(expr: Expr, variable: string, point: number, sign: 1 | -1): number[] | undefined {
  const out: number[] = [];
  for (const h of LADDER) {
    let y: number;
    try {
      y = Symbolic.evaluate(expr, { [variable]: point + sign * h });
    } catch {
      return undefined;
    }
    if (!Number.isFinite(y)) return undefined;
    out.push(y);
  }
  return out;
}

/**
 * The engine computes a limit numerically (a one-sided step of about 1e-6, then L'Hopital rounds), which is unreliable
 * for two families the engine cannot see: an expression that oscillates (cos(1/x) from the right answers 0.937) and a
 * 0/0 form whose cancellation noise at 1e-6 swamps the value ((exp(x^2)-1-x^2-x^4/2)/x^6 at 0 answers 8.9e19 instead of
 * 1/6). Before a finite answer is returned it is checked against the expression's own values on the side(s) being
 * approached, and the call fails instead of returning a confident wrong number when
 *   - the values settle (four in a row within 1%) and the engine's answer is more than 5% away from where they settled, or
 *   - they never settle and keep changing direction with amplitude (they oscillate, so the limit does not exist).
 * Slowly converging or noisy cases satisfy neither test and keep the engine's answer.
 */
function crossCheckLimit(expr: Expr, variable: string, point: number, direction: "left" | "right" | "both", value: number): void {
  if (!Number.isFinite(value)) return;
  const sides: Array<["left" | "right", 1 | -1]> = direction === "left" ? [["left", -1]] : direction === "right" ? [["right", 1]] : [["left", -1], ["right", 1]];
  for (const [name, sign] of sides) {
    const vals = sideValues(expr, variable, point, sign);
    if (vals === undefined) continue;
    // The earliest four consecutive values within 1% of each other: where the expression has settled before cancellation
    // noise (which starts around an offset of 1e-2 for a high-order 0/0 form) can set in.
    let settled: number | undefined;
    for (let i = 0; i + 3 < vals.length; i++) {
      const w = vals.slice(i, i + 4);
      if (Math.max(...w) - Math.min(...w) <= 0.01 * Math.max(1, Math.abs(w[3] as number))) {
        settled = w[3] as number;
        break;
      }
    }
    if (settled !== undefined) {
      if (Math.abs(value - settled) > 0.05 * Math.max(1, Math.abs(settled))) {
        throw new Error(
          `the numerical limit (${fmt(value)}) disagrees with the expression's own values from the ${name}, which settle near ${fmt(settled)}; the engine's method is not reliable for this expression, so no value is returned`,
        );
      }
      continue;
    }
    const scale = Math.max(1, ...vals.map(Math.abs));
    let flips = 0;
    let tailFlips = 0;
    let prev = 0;
    for (let i = 1; i < vals.length; i++) {
      const d = (vals[i] as number) - (vals[i - 1] as number);
      if (Math.abs(d) <= 1e-3 * scale) continue;
      if (prev !== 0 && Math.sign(d) !== prev) {
        flips++;
        if (i >= vals.length - 4) tailFlips++;
      }
      prev = Math.sign(d);
    }
    // A fast but convergent expression (sin(1000*x)/x) wiggles at large offsets and then runs straight into its limit;
    // only one that is still changing direction at the smallest offsets is treated as oscillating.
    if (flips >= 3 && tailFlips >= 1) {
      throw new Error(`the expression oscillates as ${variable} approaches ${point} from the ${name}, so the limit does not exist (the numerical answer would have been ${fmt(value)})`);
    }
  }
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
  const value = Symbolic.limit(expr, req.variable, req.point, req.direction);
  crossCheckLimit(expr, req.variable, req.point, req.direction, value);
  return { value };
}

/**
 * A derivative that is not continuous at the center (abs, sign, floor): the gap between its values just left and just
 * right of the center stays the same when the offset shrinks tenfold (a smooth function's gap shrinks with it, and
 * evaluation noise is far below 1e-3). `undefined` when there is no such jump or the values cannot be evaluated.
 */
function jumpAcross(term: Expr, variable: string, center: number): { left: number; right: number } | undefined {
  const d2 = 1e-9 * Math.max(1, Math.abs(center));
  const at = (x: number): number => {
    try {
      return Symbolic.evaluate(term, { [variable]: x });
    } catch {
      return NaN;
    }
  };
  const [l1, r1, l2, r2] = [at(center - 10 * d2), at(center + 10 * d2), at(center - d2), at(center + d2)];
  if (![l1, r1, l2, r2].every(Number.isFinite)) return undefined;
  const gap1 = Math.abs(l1 - r1);
  const gap2 = Math.abs(l2 - r2);
  const scale = Math.max(1, Math.abs(l2), Math.abs(r2));
  return gap2 > 1e-3 * scale && gap2 >= 0.5 * gap1 ? { left: l2, right: r2 } : undefined;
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
  const others = Symbolic.freeVariables(term).filter((name) => name !== v);
  if (others.length > 0) {
    throw new Error(`the expression also contains ${others.join(", ")}; symbolic_taylor expands in ${v} only, so replace the other variables with numbers first (symbolic_substitute)`);
  }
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
    const jump = jumpAcross(term, v, center);
    if (jump !== undefined) {
      throw new Error(
        `the expression is not smooth at ${v} = ${center}: its derivative of order ${n} is ${fmt(jump.left)} just left of the center and ${fmt(jump.right)} just right of it (a kink or jump, as in abs, sign or floor), so there is no Taylor series there; choose another center`,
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
  // `substitute` of the variable for itself is the term-by-term simplification `Symbolic.taylor` ends with. From
  // math 0.4.0, `Symbolic.simplify` also expands polynomials, which would undo the form (x - center)^n.
  return exprOut(Symbolic.substitute(result, v, { type: "var", name: v }));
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
    case "symbolic_simplify":
      return exprOut(Symbolic.simplify(req.expression));
    case "symbolic_differentiate":
      return exprOut(Symbolic.differentiate(req.expression, req.variable));
    case "symbolic_integrate":
      if (req.lower !== undefined && req.upper !== undefined) {
        return { value: Symbolic.integrateDefinite(req.expression, req.lower, req.upper, req.variable) };
      }
      return exprOut(Symbolic.integrate(req.expression, req.variable));
    case "symbolic_solve":
      return { solutions: Symbolic.solve(asZeroEquals(req.expression), req.variable).map(exprOut) };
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
