# @johnhenry/math-plus-mcp

[![npm version](https://img.shields.io/npm/v/%40johnhenry%2Fmath-plus-mcp.svg)](https://www.npmjs.com/package/@johnhenry/math-plus-mcp)
[![license](https://img.shields.io/npm/l/%40johnhenry%2Fmath-plus-mcp.svg)](../../LICENSE)

An [MCP](https://modelcontextprotocol.io/extensions/skills/overview) server exposing the math family's
math engines as agent-callable tools: exact symbolic computation
(@johnhenry/math's `Symbolic` CAS) plus guarded numeric tensor/linalg/stats
conveniences (sixteen tools). Fast-starting, pure JS, no kernel, no license check — run it
anywhere Node runs.

```bash
# stdio transport — works with any MCP host
npx -y @johnhenry/math-plus-mcp

# e.g. with Claude Code:
claude mcp add math-plus -- npx -y @johnhenry/math-plus-mcp
```

On Node 24, npm warns (`EBADENGINE`) that `@johnhenry/math` asks for Node 26. The server
runs on Node 24 with it, and CI tests that. With npm's `engine-strict`, or Yarn 1, the install
stops instead; use Node 26 there.

## Skills

The server also serves three agent skills about using it well, through the MCP
[Skills extension](https://modelcontextprotocol.io/extensions/skills/overview) (SEP-2640, id
`io.modelcontextprotocol/skills`): `math-plus-mcp` (start here),
`math-plus-symbolic` and `math-plus-numeric`. They ship in the npm package
under `skills/` and are listed by `skills/list` for clients that support the
extension (protocol 2026-07-28); other clients just see the tools.

## Tools

| Tool | What it does |
|---|---|
| `symbolic_parse` | Parse/normalize an expression; returns text, LaTeX, free variables |
| `symbolic_simplify` | Exact symbolic simplification |
| `symbolic_differentiate` | d/d(variable), exact |
| `symbolic_integrate` | Indefinite (symbolic) or definite (numeric, with `lower`/`upper`) |
| `symbolic_solve` | Solve `lhs = rhs` or zero-equals form for a variable (polynomials ≤ degree 6) |
| `symbolic_evaluate` | Numeric evaluation with variable bindings |
| `symbolic_limit` | Limit at a point or at `inf`/`-inf`, one- or two-sided (numeric, usually ~6 digits; errors when the two sides disagree, when the expression oscillates, or when the numeric answer contradicts the expression's own values near the point) |
| `symbolic_taylor` | Taylor polynomial about a center, order 0 to 10 (errors, rather than guessing, when derivatives grow too large, when the center is a kink such as `abs(x)` at 0, or when other variables are present) |
| `symbolic_expand` | Expand products and small integer powers of sums |
| `symbolic_factor` | Factor a polynomial (common factor, rational roots, final quadratic) |
| `symbolic_substitute` | Replace a variable by an expression, then simplify |
| `symbolic_solve_system` | Solve a square system of linear equations |
| `linalg_solve` | Solve A·x = b (LU with partial pivoting, at most 500 x 500); refuses non-square, singular and ill-conditioned input; returns `residualNorm` |
| `linalg_ops` | `det`, `rank`, `inv`, `matmul` on matrices up to 100 x 100 |
| `tensor_pipeline` | Chain of ops from a **closed** op table over a matrix — not code execution |
| `stats_summary` | count/mean/std/min/max/median for a list of numbers |

Every tool is pure and says so in its MCP annotations (`readOnlyHint`, `idempotentHint`, `destructiveHint: false`,
`openWorldHint: false`). Successful results carry the same JSON twice: as the text content (as in every earlier
release) and as `structuredContent`; tools whose result shape is fixed also declare an `outputSchema`
(`symbolic_integrate` and `linalg_ops` vary with their arguments and declare none). The server reports the
package's own version.

### Numbers that are not finite

One convention across the package: `NaN` and `±Infinity` come out as JSON `null`, in the text content and in
`structuredContent` alike, so numeric fields in an `outputSchema` are `number | null`. A `null` means "not a finite
number or not determinable" (a missing variable, `1/0`, a limit the engine cannot settle), never an error by itself.
(`@johnhenry/math-grapher` uses a different replacer for plotting data; this package does not.)

### `linalg_solve`, `linalg_ops` and singular matrices

`a` must be non-empty, rectangular and square, and `b` must have one entry per row, or the call is an `isError`
result. The singularity rule: scale `a` by an exact power of two so its largest entry is about 1, factor it with
partial-pivoting LU, and refuse the matrix when the smallest pivot is at or below `1e-10`. That makes the test
relative to the size of the matrix (a matrix of `1e-20`s is judged like a matrix of `1`s) and refuses condition
numbers above roughly `1e10`. `linalg_solve` additionally checks the backward error
`‖Ax−b‖∞ / (‖A‖∞‖x‖∞ + ‖b‖∞) ≤ 1e-8`. `x` is computed in 64-bit floats; `residualNorm` is `‖Ax−b‖₂` in the units of
`b`. `inv` uses the same rule; `rank` is a numerical rank (RREF with a `1e-9` threshold after the same scaling);
`det` is not refused for singular input (it is simply about 0).

## Security posture (v1 scope, by design)

- **No arbitrary code execution anywhere.** Expression strings go through
  `Symbolic.parse` — a closed parser over a fixed grammar, not `eval`.
  Numeric tools dispatch over a fixed op table; unknown ops are rejected
  with the list of what's allowed.
- **Stateless per call.** No sessions, no notebook state, nothing persists
  between calls.
- **Size-capped inputs** (1e6 elements) so a mis-typed request errors fast
  instead of exhausting host memory.
- **Hostile-expression guards on the tools added in 0.3.0** (limit, taylor, expand, factor, substitute,
  solve_system, `linalg_ops`). Static checks run first and reject in microseconds: expression length (2000
  characters), parsed size (1000 nodes), nesting depth (300), `sum`/`product` ranges (numeric constants, at most
  1000 iterations in total), an expansion estimated to exceed 300 terms, a substitution estimated to exceed 20000
  nodes, Taylor derivatives larger than 10000 nodes, matrices above 100 x 100. Whatever those cannot predict is
  stopped by a worker thread with a 5 s / 256 MB limit when the host has `node:worker_threads` (Node always; not a
  browser bundle, where only the static checks apply). The worker is created per call and discarded.
  At most 4 workers run at once (up to 64 more calls wait, then calls are refused as busy); if a worker cannot start
  at all (for example the package was bundled without its `worker.js`) that call runs inline, with the static checks only.
- **`symbolic_simplify`, `symbolic_differentiate`, `symbolic_integrate` and `symbolic_solve` run in the same worker**,
  so an expression that is slow to work on (a power tower `x^x^x^...` of a few hundred terms used to keep the server
  busy for minutes) stops with an `isError` result after 5 s or 256 MB and never blocks other calls. Each call pays
  for a worker start, and can get the busy error described above. These tools have no size checks, so where no worker
  is available they are not bounded.
  The nine original tools keep their original behaviour, results and messages for every input they accepted before,
  with three exceptions that bound a term-by-term loop: `symbolic_evaluate` refuses a `sum`/`product`
  that would run more than 5,000,000 iterations (it used to run for as long as asked: 1e8 took 12 s), definite
  `symbolic_integrate` more than 20,000 (the engine evaluates the integrand about 1,500 times), and `linalg_solve`
  a system over 500 x 500 (1000 x 1000 blocked the server for about 14 s), plus the 5 s / 256 MB limit above.
- Tool failures return MCP `isError` results with the underlying message —
  never protocol-level exceptions.

## Programmatic use

```ts
import { createServer, buildServer } from "@johnhenry/math-plus-mcp";

const withSkills = await createServer(); // tools + bundled skills (what the CLI runs)
const toolsOnly = buildServer();         // tools only, synchronous, as before
```

### In a browser

A bundler that builds for the browser (the `browser` condition in `exports`) gets an entry without Node's
built-ins, with the same names and the same sixteen tools. There are no skills: `createServer()` gives what
`buildServer()` gives, `skillsDir` is `undefined`, and `loadSkills()` rejects. Connect it with an in-memory
transport. The tools run on the thread that calls them, without the 5 s and 256 MB limits; see the safety notes
above before you pass on input that you do not trust. Bundlers for edge runtimes that use this condition get the same entry.

### Mounting the tools on your own server

To add the sixteen tools to an `McpServer` you already run (your own name, version, other tools), use
`registerMathTools`. It creates no server and attaches no skills; tool names, descriptions, schemas and
results are exactly what `buildServer()` serves. `registerMathTools` mounts all sixteen tools; there is no
subset option.

```ts
import { McpServer } from "@modelcontextprotocol/server";
import { registerMathTools } from "@johnhenry/math-plus-mcp";

const server = new McpServer({ name: "my-server", version: "1.0.0" });
registerMathTools(server); // once per server: a second call throws the SDK's duplicate-tool error
```

`@modelcontextprotocol/server` (^2.5.0) and `zod` (^4.2.0) are **peer dependencies**, so your app and this
package share one copy (needed for the `McpServer` you pass in to accept these tools' zod schemas). npm 7+, pnpm 8+ and Bun
install them for you; with Yarn, older pnpm or `legacy-peer-deps`, add them to your own dependencies.

Built on `@modelcontextprotocol/server` 2.x (zod 4). The original nine tools' names, descriptions, input schemas
and text results are unchanged except where the 0.3.0 changelog says otherwise (`linalg_solve`).

## What this server does NOT do

- No matrix arguments *between* `tensor_pipeline` steps; use `linalg_ops` `matmul` for a product.
- No ODE solving or step-by-step derivations, though @johnhenry/math supports them.
- `symbolic_limit` is numeric (usually about 6 digits; slowly converging cases such as `sqrt(x)` at 0 are coarser, and `null` means "no finite value found", not proof of divergence: `x*sin(1/x)` at 0 and `(1+1/x)^x` at `inf` give `null`), not a symbolic limit; `symbolic_taylor` coefficients are decimal
  numbers; `symbolic_factor` handles univariate polynomials with numeric coefficients only; `symbolic_solve_system`
  handles linear systems only.
- No HTTP/SSE transport — stdio only.
