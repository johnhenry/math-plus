/**
 * @johnhenry/math-plus-mcp (issue #45): agent-callable math tools over the Model Context
 * Protocol. The design constraints, from the issue and this family's own
 * precedents (llmtm's security-gating rule, PLAN.md non-goal 2's no-eval
 * stance):
 *
 * - NO arbitrary code execution. Every tool takes structured, typed inputs.
 *   Expression strings pass through `Symbolic.parse` -- a closed parser over
 *   a fixed grammar, not `eval`.
 * - Stateless per call (v1): no sessions, no notebook state, nothing to leak
 *   between calls. This keeps the security story trivial.
 * - Numeric tools run a CLOSED op set (see `PIPELINE_OPS`), sized-capped
 *   inputs, and return plain JSON -- an agent cannot construct anything the
 *   op table doesn't name.
 *
 * The star is symbolic math (agents want exact CAS answers and are bad at
 * producing them token-by-token); the numeric tools are conveniences over
 * tensor-core and `MatrixMath` from @johnhenry/math.
 */
// Namespace import, and the skills modules are imported lazily inside loadSkills(): `buildServer()` (and
// so a browser bundle that only wants the tools) must not pull in `node:fs` at module load.
import * as nodeUrl from "node:url";
import { McpServer } from "@modelcontextprotocol/server";
import type { SkillsExtension } from "@modelcontextprotocol/server/ext/skills";
import { z } from "zod";
import { Symbolic } from "@johnhenry/math";
import { Tensor } from "@johnhenry/math-plus-tensor-core";
import {
  MAX_EVAL_WORK,
  MAX_INTEGRAL_WORK,
  MAX_LINALG_DIM,
  MAX_SOLVE_DIM,
  MAX_SYSTEM_SIZE,
  MAX_TAYLOR_ORDER,
  iterationWork,
} from "./guards.ts";
import { checkedSolve, requireSquare } from "./linalg.ts";
import { asZeroEquals, type Request } from "./compute.ts";
import { runCompute } from "./sandbox.ts";

/** Upper bound on total elements accepted by the numeric tools -- an agent
 * typo ("make a 1e9-element tensor") should error fast, not OOM the host. */
const MAX_ELEMENTS = 1_000_000;

// ---- helpers -----------------------------------------------------------------

interface ToolResult {
  [x: string]: unknown;
  content: Array<{ type: "text"; text: string }>;
  structuredContent?: Record<string, unknown>;
  isError?: boolean;
}

/** Success result: the JSON text (unchanged since 0.0.x) plus the same object as `structuredContent`. The object is
 * re-parsed from the text on purpose, so both carry exactly what JSON can express: a non-finite number is `null`
 * in both (the package-wide convention; see the README). */
function ok(payload: unknown): ToolResult {
  const text = JSON.stringify(payload, null, 2);
  return { content: [{ type: "text", text }], structuredContent: JSON.parse(text) as Record<string, unknown> };
}

function err(e: unknown): ToolResult {
  const message = e instanceof Error ? e.message : String(e);
  return { content: [{ type: "text", text: `Error: ${message}` }], isError: true };
}

/** Both `Expr`-facing formats agents actually consume: plain text (re-parseable
 * by these same tools) and LaTeX (renderable). */
function exprOut(expr: Parameters<typeof Symbolic.toString>[0]): { text: string; latex: string } {
  return { text: Symbolic.toString(expr), latex: Symbolic.toLatex(expr) };
}

/** Refuses a `sum`/`product` the engine would run term by term for longer than `max` iterations (the one runaway loop in the original tools; see guards.ts). */
function limitWork(expression: string, max: number, verb: string, variables: Record<string, number> = {}): void {
  const work = iterationWork(Symbolic.parse(expression), variables);
  if (work > max) {
    throw new Error(`${verb} this would run a sum or product for about ${work.toExponential(1)} iterations; the limit is ${max.toExponential(0)}. Shorten the range or sum it by hand`);
  }
}

function toNumberMatrix(rows: number[][], what: string): Tensor {
  const cols = rows[0]?.length ?? 0;
  if (rows.length === 0 || cols === 0) throw new Error(`${what} must be a non-empty 2-D array`);
  if (rows.some((r) => r.length !== cols)) throw new Error(`${what} rows must all have the same length`);
  if (rows.length * cols > MAX_ELEMENTS) throw new Error(`${what} exceeds the ${MAX_ELEMENTS}-element cap`);
  return Tensor.from(rows.flat(), { dtype: "f64" }).reshape([rows.length, cols]);
}

// ---- the closed numeric-pipeline op table -------------------------------------

type PipelineStep = { op: string; axis?: number; scalar?: number; shape?: number[] };

/** Elementwise map for the few ops Tensor doesn't expose as methods (exp/
 * abs) -- fine at MCP scale (element cap above), and still a closed set:
 * the Math.* callee is fixed per table row, never caller-supplied. */
function mapElementwise(t: Tensor, fn: (x: number) => number): Tensor {
  const c = t.contiguous();
  return Tensor.from([...(c.data as Float64Array)].map(fn), { dtype: "f64" }).reshape([...c.shape]);
}

/** The ENTIRE numeric vocabulary of `tensor_pipeline`. Adding an op means
 * adding a row here -- there is deliberately no generic escape hatch. */
const PIPELINE_OPS: Record<string, (t: Tensor, step: PipelineStep) => Tensor> = {
  sum: (t, s) => (s.axis === undefined ? t.sum() : t.sum(s.axis)),
  mean: (t, s) => (s.axis === undefined ? t.mean() : t.mean(s.axis)),
  min: (t, s) => (s.axis === undefined ? t.min() : t.min(s.axis)),
  max: (t, s) => (s.axis === undefined ? t.max() : t.max(s.axis)),
  abs: (t) => mapElementwise(t, Math.abs),
  exp: (t) => mapElementwise(t, Math.exp),
  log: (t) => t.log(),
  sqrt: (t) => t.sqrt(),
  neg: (t) => t.mul(-1),
  transpose: (t) => t.transpose(),
  reshape: (t, s) => {
    if (!s.shape) throw new Error("reshape requires a shape parameter");
    return t.reshape(s.shape);
  },
  addScalar: (t, s) => {
    if (s.scalar === undefined) throw new Error("addScalar requires a scalar parameter");
    return t.add(s.scalar);
  },
  mulScalar: (t, s) => {
    if (s.scalar === undefined) throw new Error("mulScalar requires a scalar parameter");
    return t.mul(s.scalar);
  },
};

function tensorToJson(t: Tensor): unknown {
  if (t.ndim === 0) return t.item();
  const out: unknown[] = [];
  for (let i = 0; i < (t.shape[0] as number); i++) {
    out.push(tensorToJson(t.slice({ start: i, end: i + 1 }).contiguous().reshape(t.shape.slice(1))));
  }
  return out;
}

// ---- server ------------------------------------------------------------------

/** Every tool here is pure: no state, no side effects, no network. */
const READ_ONLY = { readOnlyHint: true, idempotentHint: true, destructiveHint: false, openWorldHint: false } as const;
/** Non-finite numbers (NaN, +-Infinity) are serialized as `null` everywhere in this package, so numeric outputs are nullable. */
const num = z.number().nullable();
const exprResult = z.object({ text: z.string(), latex: z.string() });

/** The package version, read from package.json once. `"0.0.0"` where there is no file to read (a browser bundle,
 * JSR over https): the version is informational only. Uses `process.getBuiltinModule` so no Node builtin is imported. */
export const version: string = (() => {
  try {
    const url = new URL("../package.json", import.meta.url);
    if (url.protocol !== "file:") return "0.0.0";
    const fs = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process?.getBuiltinModule?.("node:fs") as
      | { readFileSync(path: URL, enc: "utf8"): string }
      | undefined;
    const v = fs === undefined ? undefined : (JSON.parse(fs.readFileSync(url, "utf8")) as { version?: unknown }).version;
    return typeof v === "string" ? v : "0.0.0";
  } catch {
    return "0.0.0";
  }
})();

/** Directory holding the skills served over the Skills extension. Resolved relative to
 * this module (`src/` in the repo, `dist/` once built), never the working directory,
 * and shipped in the npm package via `files`. `undefined` when the module is not loaded from
 * a `file:` URL (for example imported over https from JSR by Deno): there is no directory to
 * read then, and {@link createServer} degrades to tools only instead of failing at import. */
export const skillsDir: string | undefined = (() => {
  const url = new URL("../skills", import.meta.url);
  return url.protocol === "file:" ? nodeUrl.fileURLToPath(url) : undefined;
})();

/** The loaded skill catalog (attach it to any number of servers). */
export type SkillsCatalog = Awaited<ReturnType<typeof SkillsExtension.load>>;

/** Load the bundled skills. Strict: a malformed skill fails loudly instead of being skipped. */
export async function loadSkills(): Promise<SkillsCatalog> {
  if (skillsDir === undefined) throw new Error("bundled skills are not available: this module was not loaded from a file: URL");
  const [{ SkillsExtension }, { nodeSkillFiles }] = await Promise.all([
    import("@modelcontextprotocol/server/ext/skills"),
    import("@modelcontextprotocol/server/ext/skills/node"),
  ]);
  return SkillsExtension.load(nodeSkillFiles(skillsDir), { strict: true });
}

/**
 * The math tools as a bare `McpServer` (synchronous, no skills): the pre-v2 entry point,
 * unchanged. Use {@link createServer} to also serve the bundled skills.
 */
export function buildServer(): McpServer {
  const server = new McpServer({ name: "@johnhenry/math-plus-mcp", version });
  registerMathTools(server);
  return server;
}

/**
 * Register exactly the sixteen math tools on a server you own: the original nine (`symbolic_parse`,
 * `symbolic_simplify`, `symbolic_differentiate`, `symbolic_integrate`, `symbolic_solve`, `symbolic_evaluate`,
 * `linalg_solve`, `tensor_pipeline`, `stats_summary`) and, since 0.3.0, `symbolic_limit`, `symbolic_taylor`,
 * `symbolic_expand`, `symbolic_factor`, `symbolic_substitute`, `symbolic_solve_system` and `linalg_ops`. It creates
 * no server, attaches no skills and does not touch the server's name, version or capabilities beyond what
 * `registerTool` itself does.
 *
 * Not idempotent: calling it twice on the same server throws the SDK's duplicate-registration error
 * (and may leave the first call's tools in place), as would registering any tool name twice.
 */
export function registerMathTools(server: McpServer): void {
  server.registerTool(
    "symbolic_parse",
    {
      description:
        "Parse a math expression (e.g. 'x^2 + sin(x)*3') and return its normalized text form, LaTeX, and free variables. Use this to validate/normalize before other symbolic tools.",
      inputSchema: z.object({ expression: z.string() }),
      outputSchema: z.object({ text: z.string(), latex: z.string(), freeVariables: z.array(z.string()) }),
      annotations: READ_ONLY,
    },
    ({ expression }) => {
      try {
        const e = Symbolic.parse(expression);
        return ok({ ...exprOut(e), freeVariables: Symbolic.freeVariables(e) }) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "symbolic_simplify",
    {
      description: "Simplify a math expression symbolically (exact, not numeric). Returns text + LaTeX.",
      inputSchema: z.object({ expression: z.string() }),
      outputSchema: exprResult,
      annotations: READ_ONLY,
    },
    ({ expression }) => {
      try {
        return ok(exprOut(Symbolic.simplify(expression))) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "symbolic_differentiate",
    {
      description: "Differentiate an expression with respect to a variable (default 'x'). Exact symbolic result as text + LaTeX.",
      inputSchema: z.object({ expression: z.string(), variable: z.string().default("x") }),
      outputSchema: exprResult,
      annotations: READ_ONLY,
    },
    ({ expression, variable }) => {
      try {
        return ok(exprOut(Symbolic.differentiate(expression, variable))) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "symbolic_integrate",
    {
      description:
        "Integrate an expression with respect to a variable (default 'x'). Omit lower/upper for the indefinite integral (symbolic text + LaTeX, no '+C'); provide both for a definite integral (number).",
      inputSchema: z.object({
        expression: z.string(),
        variable: z.string().default("x"),
        lower: z.number().optional(),
        upper: z.number().optional(),
      }),
      // No outputSchema: the shape depends on the arguments ({text, latex} indefinite, {value} definite).
      annotations: READ_ONLY,
    },
    ({ expression, variable, lower, upper }) => {
      try {
        if (lower !== undefined !== (upper !== undefined)) {
          throw new Error("provide both lower and upper for a definite integral, or neither");
        }
        if (lower !== undefined && upper !== undefined) {
          limitWork(expression, MAX_INTEGRAL_WORK, "integrating");
          return ok({ value: Symbolic.integrateDefinite(expression, lower, upper, variable) });
        }
        return ok(exprOut(Symbolic.integrate(expression, variable)));
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "symbolic_solve",
    {
      description:
        "Solve an equation for a variable (default 'x'). Accepts 'lhs = rhs' or the zero-equals form (an expression assumed = 0). Polynomial equations up to degree 6. Returns all solutions as text + LaTeX.",
      inputSchema: z.object({ expression: z.string(), variable: z.string().default("x") }),
      outputSchema: z.object({ solutions: z.array(exprResult) }),
      annotations: READ_ONLY,
    },
    ({ expression, variable }) => {
      try {
        const solutions = Symbolic.solve(asZeroEquals(expression), variable);
        return ok({ solutions: solutions.map(exprOut) }) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "symbolic_evaluate",
    {
      description:
        "Numerically evaluate an expression with the given variable values, e.g. expression='x^2+y', variables={x:3,y:1} -> 10.",
      inputSchema: z.object({ expression: z.string(), variables: z.record(z.string(), z.number()).default({}) }),
      outputSchema: z.object({ value: num }),
      annotations: READ_ONLY,
    },
    ({ expression, variables }) => {
      try {
        limitWork(expression, MAX_EVAL_WORK, "evaluating", variables);
        return ok({ value: Symbolic.evaluate(expression, variables) }) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "linalg_solve",
    {
      description:
        "Solve the linear system A·x = b exactly (LU with partial pivoting). a: square matrix as number[][]; b: number[]. Returns x as number[].",
      inputSchema: z.object({ a: z.array(z.array(z.number())), b: z.array(z.number()) }),
      outputSchema: z.object({ x: z.array(num), residualNorm: num }),
      annotations: READ_ONLY,
    },
    ({ a, b }) => {
      try {
        if (b.length > MAX_ELEMENTS) throw new Error(`b exceeds the ${MAX_ELEMENTS}-element cap`);
        toNumberMatrix(a, "a"); // non-empty, rectangular, element cap (the messages predate 0.3.0)
        const n = requireSquare(a);
        if (n > MAX_SOLVE_DIM) throw new Error(`a is ${n} x ${n}; linalg_solve accepts at most ${MAX_SOLVE_DIM} x ${MAX_SOLVE_DIM}`);
        if (b.length !== n) throw new Error(`b must have ${n} entries (one per row of a), got ${b.length}`);
        return ok(checkedSolve(a, b)) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "tensor_pipeline",
    {
      description:
        `Run a short pipeline of named numeric ops over a matrix (number[][]), NOT arbitrary code. Ops: ${Object.keys(PIPELINE_OPS).join(", ")}. Each step: {op, axis?, scalar?, shape?}. Returns the resulting value/array plus its shape.`,
      inputSchema: z.object({
        data: z.array(z.array(z.number())),
        ops: z
          .array(
            z.object({
              op: z.string(),
              axis: z.number().int().optional(),
              scalar: z.number().optional(),
              shape: z.array(z.number().int()).optional(),
            }),
          )
          .max(16),
      }),
      outputSchema: z.object({ shape: z.array(z.number()), result: z.unknown() }),
      annotations: READ_ONLY,
    },
    ({ data, ops }) => {
      try {
        let t = toNumberMatrix(data, "data");
        for (const step of ops) {
          const fn = PIPELINE_OPS[step.op];
          if (!fn) throw new Error(`unknown op "${step.op}" -- the closed op set is: ${Object.keys(PIPELINE_OPS).join(", ")}`);
          t = fn(t, step);
          if (t.size > MAX_ELEMENTS) throw new Error(`intermediate result exceeds the ${MAX_ELEMENTS}-element cap`);
        }
        return ok({ shape: t.shape, result: tensorToJson(t) }) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  server.registerTool(
    "stats_summary",
    {
      description: "Descriptive statistics for a list of numbers: count, mean, population/sample std, min, max, median.",
      inputSchema: z.object({ values: z.array(z.number()).min(1).max(MAX_ELEMENTS) }),
      outputSchema: z.object({ count: z.number(), mean: num, populationStd: num, sampleStd: num, min: num, max: num, median: num }),
      annotations: READ_ONLY,
    },
    ({ values }) => {
      try {
        const t = Tensor.from(values, { dtype: "f64" });
        const sorted = [...values].sort((x, y) => x - y);
        const n = values.length;
        const median = n % 2 === 1 ? sorted[(n - 1) / 2] : ((sorted[n / 2 - 1] as number) + (sorted[n / 2] as number)) / 2;
        const mean = t.mean().item() as number;
        const deviations = t.sub(mean);
        const popVar = (deviations.mul(deviations).sum().item() as number) / n;
        return ok({
          count: n,
          mean,
          populationStd: Math.sqrt(popVar),
          sampleStd: n > 1 ? Math.sqrt((popVar * n) / (n - 1)) : 0,
          min: sorted[0],
          max: sorted[n - 1],
          median,
        }) as never;
      } catch (e) {
        return err(e);
      }
    },
  );

  // ---- added in 0.3.0 ---------------------------------------------------------------------------
  // These run through `runCompute`: static size guards first, then a worker thread with a time and memory limit
  // where the host has one. Each is its own tool (not one `symbolic_transform {op}`): the argument sets differ
  // (point/direction, order/center, replacement), so each gets a focused description and a flat schema that every
  // client handles, and a model picking a tool by name finds `symbolic_factor` without reading an enum.

  const variableArg = z.string().min(1).max(64).default("x");

  server.registerTool(
    "symbolic_limit",
    {
      description:
        "Limit of an expression as a variable (default 'x') approaches a point: a number, or 'inf' / '-inf'. direction 'left', 'right' or 'both' (default; errors when the two sides visibly disagree, as for abs(x)/x or 1/x at 0). The engine computes limits numerically (L'Hopital on 0/0 forms), so the value is approximate (about 6 digits), and a divergent limit shows as null or a huge number such as 1e6.",
      inputSchema: z.object({
        expression: z.string(),
        variable: variableArg,
        point: z.union([z.number(), z.enum(["inf", "-inf"])]),
        direction: z.enum(["left", "right", "both"]).default("both"),
      }),
      outputSchema: z.object({ value: num }),
      annotations: READ_ONLY,
    },
    async ({ expression, variable, point, direction }) => guarded({ tool: "symbolic_limit", expression, variable, point, direction }),
  );

  server.registerTool(
    "symbolic_taylor",
    {
      description: `Taylor polynomial of an expression about a center (default 0) up to an order (default 4, maximum ${MAX_TAYLOR_ORDER}), in a variable (default 'x'). Coefficients are decimal numbers, so non-dyadic fractions can appear as decimals. Returns text + LaTeX.`,
      inputSchema: z.object({
        expression: z.string(),
        variable: variableArg,
        center: z.number().default(0),
        order: z.number().int().min(0).max(MAX_TAYLOR_ORDER).default(4),
      }),
      outputSchema: exprResult,
      annotations: READ_ONLY,
    },
    async ({ expression, variable, center, order }) => guarded({ tool: "symbolic_taylor", expression, variable, center, order }),
  );

  server.registerTool(
    "symbolic_expand",
    {
      description:
        "Expand products and small integer powers of sums, e.g. (x+1)^2*(x-1) -> x^3 + x^2 - x - 1. Powers above 8 are left alone; an expansion estimated to exceed 300 terms is refused. Returns text + LaTeX.",
      inputSchema: z.object({ expression: z.string() }),
      outputSchema: exprResult,
      annotations: READ_ONLY,
    },
    async ({ expression }) => guarded({ tool: "symbolic_expand", expression }),
  );

  server.registerTool(
    "symbolic_factor",
    {
      description:
        "Factor a polynomial in a variable (default 'x'): common numeric factor, common power of the variable, rational roots, and a final quadratic. An irreducible remainder is left as is, and a non-polynomial comes back simplified but unfactored. Returns text + LaTeX.",
      inputSchema: z.object({ expression: z.string(), variable: variableArg }),
      outputSchema: exprResult,
      annotations: READ_ONLY,
    },
    async ({ expression, variable }) => guarded({ tool: "symbolic_factor", expression, variable }),
  );

  server.registerTool(
    "symbolic_substitute",
    {
      description:
        "Replace every occurrence of a variable (default 'x') in an expression by another expression, then simplify, e.g. expression='x^2+y', variable='x', replacement='y+1'. Returns text + LaTeX.",
      inputSchema: z.object({ expression: z.string(), variable: variableArg, replacement: z.string() }),
      outputSchema: exprResult,
      annotations: READ_ONLY,
    },
    async ({ expression, variable, replacement }) => guarded({ tool: "symbolic_substitute", expression, variable, replacement }),
  );

  server.registerTool(
    "symbolic_solve_system",
    {
      description: `Solve a square system of LINEAR equations, one per variable (at most ${MAX_SYSTEM_SIZE}). Each equation is 'lhs = rhs' or an expression assumed = 0. Returns {solution: {variable: number}}. Nonlinear, singular and under/over-determined systems are errors.`,
      inputSchema: z.object({
        equations: z.array(z.string()).min(1).max(MAX_SYSTEM_SIZE),
        variables: z.array(z.string().min(1).max(64)).min(1).max(MAX_SYSTEM_SIZE),
      }),
      outputSchema: z.object({ solution: z.record(z.string(), num) }),
      annotations: READ_ONLY,
    },
    async ({ equations, variables }) => guarded({ tool: "symbolic_solve_system", equations, variables }),
  );

  server.registerTool(
    "linalg_ops",
    {
      description: `Matrix operations on number[][] (each dimension at most ${MAX_LINALG_DIM}). op 'det' -> {value}; 'rank' -> {rank} (numerical rank); 'inv' -> {inverse} (errors if singular or ill-conditioned); 'matmul' (needs b) -> {shape, result}. det, rank and inv need a square a (rank accepts any rectangular a).`,
      inputSchema: z.object({
        op: z.enum(["det", "inv", "rank", "matmul"]),
        a: z.array(z.array(z.number())),
        b: z.array(z.array(z.number())).optional(),
      }),
      // No outputSchema: the shape depends on op.
      annotations: READ_ONLY,
    },
    async ({ op, a, b }) => guarded({ tool: "linalg_ops", op, a, ...(b === undefined ? {} : { b }) }),
  );
}

/** Run a 0.3.0 tool's request through the guards and the sandbox, shaping the outcome as a tool result. */
async function guarded(req: Request): Promise<never> {
  try {
    return ok(await runCompute(req)) as never;
  } catch (e) {
    return err(e) as never;
  }
}

/**
 * The math tools plus the bundled skills (SEP-2640 Skills extension: `skills/list`,
 * `skills/get`, `skill://` resources). Async because the skill catalog is read from disk.
 * Pass a catalog from {@link loadSkills} to reuse one across servers; one catalog may be
 * attached to any number of servers, but each server takes only one skills extension.
 */
export async function createServer(catalog?: SkillsCatalog): Promise<McpServer> {
  const server = buildServer();
  if (catalog === undefined && skillsDir === undefined) return server; // e.g. JSR over https: tools only
  (catalog ?? (await loadSkills())).attach(server);
  return server;
}
