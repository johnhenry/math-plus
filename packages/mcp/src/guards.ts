/**
 * Static guards for the tools added in 0.3.0. They run BEFORE any symbolic work, on the parsed expression, so a
 * hostile input is rejected in microseconds instead of being handed to an engine whose cost is exponential in
 * the expression's shape. They are deterministic (no clocks, no worker), so they also protect hosts that mount
 * `registerMathTools` where a worker thread is unavailable (a browser bundle). The time/memory limit in
 * `sandbox.ts` is the second line of defence for what static counting cannot predict (for example how many
 * L'Hopital rounds a limit needs).
 *
 * The nine original tools do not use the size guards above (their inputs and outputs are frozen by the baseline
 * fixture), except for the two checks that bound a loop the engine runs term by term: {@link iterationWork}
 * (`symbolic_evaluate`, definite `symbolic_integrate`) and {@link MAX_SOLVE_DIM} (`linalg_solve`). Inputs under
 * those limits produce byte-identical results. simplify, differentiate, integrate and solve also run in the sandbox,
 * whose time and memory limit is what bounds an expression such as a tall power tower.
 */
import { Symbolic } from "@johnhenry/math";

export type Expr = ReturnType<typeof Symbolic.parse>;

/** Longest expression string accepted by the new symbolic tools. */
export const MAX_EXPR_CHARS = 2_000;
/** Most AST nodes in one expression (the parsed size, not the text size). */
export const MAX_EXPR_NODES = 1_000;
/** Deepest AST nesting. Parentheses add no depth; `sin(sin(...))`, `-(-(...))` and long `a+b+c+...` chains do. */
export const MAX_EXPR_DEPTH = 300;
/** Longest `sum(...)` / `product(...)` iteration range (nested ranges multiply). The engine evaluates them term by term. */
export const MAX_SUM_SPAN = 1_000;
/** Most terms an `symbolic_expand` result may have, estimated without expanding (an upper bound: like terms are not merged). */
export const MAX_EXPAND_TERMS = 300;
/** Most nodes `symbolic_substitute` may produce, estimated before substituting. */
export const MAX_SUBST_NODES = 20_000;
/** Highest Taylor order accepted. Most expressions stop earlier: see {@link MAX_TAYLOR_NODES}. */
export const MAX_TAYLOR_ORDER = 10;
/** Taylor stops with an error when a derivative exceeds this many nodes. The engine's derivatives of a rational or nested expression grow about 9x per order (1/(1-x): 230, 1097, 7394, 68212 nodes at orders 5 to 8), so this is where it gives up, in well under a second, instead of grinding on. */
export const MAX_TAYLOR_NODES = 10_000;
/** Most equations/variables in `symbolic_solve_system`. */
export const MAX_SYSTEM_SIZE = 20;
/** Largest matrix dimension for `linalg_ops` (inverse is O(n^4) in the reference implementation). */
export const MAX_LINALG_DIM = 100;
/** Largest `linalg_solve` system. LU is O(n^3) on the main thread: 500 x 500 takes about 1.7 s, 1000 x 1000 about 14 s. */
export const MAX_SOLVE_DIM = 500;
/** Most `sum`/`product` body evaluations one `symbolic_evaluate` call may run (about 0.6 s; 1e8 took 12 s). */
export const MAX_EVAL_WORK = 5_000_000;
/** Most body evaluations in a definite `symbolic_integrate` (the engine evaluates the integrand about 1500 times, so this is a few seconds). */
export const MAX_INTEGRAL_WORK = 20_000;

function children(e: Expr): Expr[] {
  switch (e.type) {
    case "const":
    case "var":
      return [];
    case "neg":
    case "func":
      return [e.arg];
    case "add":
    case "sub":
    case "mul":
    case "div":
    case "call2":
    case "cmp":
      return [e.left, e.right];
    case "pow":
      return [e.base, e.exp];
    case "piecewise":
      return [...e.branches.flatMap((b) => [b.cond, b.expr]), e.otherwise];
    case "sum":
    case "product":
      return [e.from, e.to, e.body];
  }
}

export interface ExprStats {
  nodes: number;
  depth: number;
  /** Occurrences of each free variable name (a `sum` index counts too; harmless for the substitution estimate). */
  varCount: Map<string, number>;
}

/** Iterative walk (no recursion, so a deep tree cannot overflow the stack here). Throws on a sum/product range that is not a small constant. */
export function measure(root: Expr): ExprStats {
  const varCount = new Map<string, number>();
  let nodes = 0;
  let depth = 0;
  const stack: Array<{ e: Expr; d: number; span: number }> = [{ e: root, d: 1, span: 1 }];
  while (stack.length > 0) {
    const { e, d, span } = stack.pop() as { e: Expr; d: number; span: number };
    nodes++;
    if (d > depth) depth = d;
    if (e.type === "var") varCount.set(e.name, (varCount.get(e.name) ?? 0) + 1);
    let childSpan = span;
    if (e.type === "sum" || e.type === "product") {
      if (e.from.type !== "const" || e.to.type !== "const") {
        throw new Error(`a ${e.type} must have numeric constant bounds (got a symbolic bound)`);
      }
      const n = Math.max(0, Math.floor(e.to.value) - Math.ceil(e.from.value) + 1);
      childSpan = span * n;
      if (!(childSpan <= MAX_SUM_SPAN)) {
        throw new Error(`a ${e.type} would iterate ${Number.isFinite(childSpan) ? childSpan : "too many"} times; the limit is ${MAX_SUM_SPAN}`);
      }
    }
    for (const c of children(e)) stack.push({ e: c, d: d + 1, span: childSpan });
  }
  return { nodes, depth, varCount };
}

/** Parse with the size caps applied. `label` names the argument in messages ("expression", "replacement", ...). */
export function checkExpression(source: string, label = "expression"): { expr: Expr; stats: ExprStats } {
  if (source.length > MAX_EXPR_CHARS) throw new Error(`${label} is too long (${source.length} characters; the limit is ${MAX_EXPR_CHARS})`);
  let expr: Expr;
  try {
    expr = Symbolic.parse(source);
  } catch (e) {
    if (e instanceof RangeError) throw new Error(`${label} is too deeply nested`);
    throw e;
  }
  const stats = measure(expr);
  if (stats.depth > MAX_EXPR_DEPTH) throw new Error(`${label} is too deeply nested (depth ${stats.depth}; the limit is ${MAX_EXPR_DEPTH})`);
  if (stats.nodes > MAX_EXPR_NODES) throw new Error(`${label} is too large (${stats.nodes} nodes; the limit is ${MAX_EXPR_NODES})`);
  return { expr, stats };
}

/** The engine's own cap on `(sum)^n` expansion (MAX_EXPAND_POWER in @johnhenry/math). */
const ENGINE_EXPAND_POWER = 8;
const SATURATE = 1e15;

/** C(t+n-1, n), saturating. */
function multiset(t: number, n: number): number {
  let c = 1;
  for (let i = 1; i <= n; i++) c = Math.min((c * (t + i - 1)) / i, SATURATE);
  return c;
}

/**
 * Upper bound on the number of terms `Symbolic.expand` would produce, computed on the tree without expanding.
 * Sums add, products multiply, `(sum)^n` for an integer n in 2..8 is at most min(t^n, C(t+n-1, n)) for a t-term sum (the engine's own
 * rule, with like terms merged), anything else keeps its operand's count. The maximum over every subtree is returned because the engine
 * also expands inside function arguments and denominators.
 */
export function estimateExpandedTerms(root: Expr): number {
  let max = 1;
  const visit = (e: Expr): number => {
    let v: number;
    switch (e.type) {
      case "const":
      case "var":
        v = 1;
        break;
      case "add":
      case "sub":
        v = visit(e.left) + visit(e.right);
        break;
      case "mul":
        v = visit(e.left) * visit(e.right);
        break;
      case "pow": {
        const tb = visit(e.base);
        visit(e.exp);
        const n = e.exp.type === "const" && Number.isInteger(e.exp.value) ? e.exp.value : 0;
        // (sum of t terms)^n has at most min(t^n, C(t+n-1, n)) distinct terms (multisets of the t terms)
        v = n >= 2 && n <= ENGINE_EXPAND_POWER && tb > 1 ? Math.min(tb ** n, multiset(tb, n)) : tb;
        break;
      }
      case "div": {
        v = visit(e.left);
        visit(e.right);
        break;
      }
      case "neg":
      case "func":
        v = visit(e.arg);
        break;
      default:
        for (const c of children(e)) visit(c);
        v = 1;
    }
    v = Math.min(v, SATURATE);
    if (v > max) max = v;
    return v;
  };
  visit(root);
  return max;
}

/**
 * Body evaluations a numeric evaluation of `root` would run inside `sum` / `product` (nested ranges multiply; the
 * body's own node count is not included, so this is a lower bound on the work). Bounds are numbers, or are
 * evaluated with `variables`; a bound that cannot be evaluated yet (it depends on an integration variable) counts as 1,
 * so this is a guard against the obvious runaway loop, not a proof of cost. Iterative, so a deep tree cannot overflow the stack.
 */
export function iterationWork(root: Expr, variables: Record<string, number> = {}): number {
  const bound = (e: Expr): number | undefined => {
    if (e.type === "const") return e.value;
    try {
      const v = Symbolic.evaluate(e, variables);
      return Number.isFinite(v) ? v : undefined;
    } catch {
      return undefined;
    }
  };
  let work = 0;
  const stack: Array<{ e: Expr; span: number }> = [{ e: root, span: 1 }];
  while (stack.length > 0) {
    const { e, span } = stack.pop() as { e: Expr; span: number };
    let childSpan = span;
    if (e.type === "sum" || e.type === "product") {
      const from = bound(e.from);
      const to = bound(e.to);
      const n = from === undefined || to === undefined ? 1 : Math.max(0, Math.floor(to) - Math.ceil(from) + 1);
      childSpan = Math.min(span * n, SATURATE);
      work += childSpan;
      if (work >= SATURATE) return SATURATE;
    }
    for (const c of children(e)) stack.push({ e: c, span: childSpan });
  }
  return work;
}

/** Refuses a `sum`/`product` the engine would run term by term for longer than `max` iterations (the one runaway loop in the original tools). */
export function limitWork(expression: string, max: number, verb: string, variables: Record<string, number> = {}): void {
  const work = iterationWork(Symbolic.parse(expression), variables);
  if (work > max) {
    throw new Error(`${verb} this would run a sum or product for about ${work.toExponential(1)} iterations; the limit is ${max.toExponential(0)}. Shorten the range or sum it by hand`);
  }
}
