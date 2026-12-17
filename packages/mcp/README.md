# @johnhenry/math-plus-mcp

[![npm version](https://img.shields.io/npm/v/%40johnhenry%2Fmath-plus-mcp.svg)](https://www.npmjs.com/package/@johnhenry/math-plus-mcp)
[![license](https://img.shields.io/npm/l/%40johnhenry%2Fmath-plus-mcp.svg)](../../LICENSE)

An [MCP](https://modelcontextprotocol.io/extensions/skills/overview) server exposing the math family's
math engines as agent-callable tools: exact symbolic computation
(@johnhenry/math's `Symbolic` CAS) plus guarded numeric tensor/linalg/stats
conveniences. Fast-starting, pure JS, no kernel, no license check — run it
anywhere Node runs.

```bash
# stdio transport — works with any MCP host
npx math-plus-mcp

# e.g. with Claude Code:
claude mcp add math-plus -- npx math-plus-mcp
```

## Skills

The server also serves three agent skills about using it well, through the MCP
[Skills extension](https://modelcontextprotocol.io/extensions/skills/overview) (SEP-2640, id
`io.modelcontextprotocol/skills`): `math-plus-mcp` (start here),
`math-plus-symbolic` and `math-plus-numeric`. They ship in the npm package
under `skills/` and are listed by `skills/list` for clients that support the
extension (protocol 2026-07-28); other clients just see the tools.

## Tools (v1)

| Tool | What it does |
|---|---|
| `symbolic_parse` | Parse/normalize an expression; returns text, LaTeX, free variables |
| `symbolic_simplify` | Exact symbolic simplification |
| `symbolic_differentiate` | d/d(variable), exact |
| `symbolic_integrate` | Indefinite (symbolic) or definite (numeric, with `lower`/`upper`) |
| `symbolic_solve` | Solve `lhs = rhs` or zero-equals form for a variable (polynomials ≤ degree 6) |
| `symbolic_evaluate` | Numeric evaluation with variable bindings |
| `linalg_solve` | Solve A·x = b (LU with partial pivoting) |
| `tensor_pipeline` | Chain of ops from a **closed** op table over a matrix — not code execution |
| `stats_summary` | count/mean/std/min/max/median for a list of numbers |

## Security posture (v1 scope, by design)

- **No arbitrary code execution anywhere.** Expression strings go through
  `Symbolic.parse` — a closed parser over a fixed grammar, not `eval`.
  Numeric tools dispatch over a fixed op table; unknown ops are rejected
  with the list of what's allowed.
- **Stateless per call.** No sessions, no notebook state, nothing persists
  between calls.
- **Size-capped inputs** (1e6 elements) so a mis-typed request errors fast
  instead of exhausting host memory.
- Tool failures return MCP `isError` results with the underlying message —
  never protocol-level exceptions.

## Programmatic use

```ts
import { createServer, buildServer } from "@johnhenry/math-plus-mcp";

const withSkills = await createServer(); // tools + bundled skills (what the CLI runs)
const toolsOnly = buildServer();         // tools only, synchronous, as before
```

### Mounting the tools on your own server

To add the nine tools to an `McpServer` you already run (your own name, version, other tools), use
`registerMathTools`. It creates no server and attaches no skills; tool names, descriptions, schemas and
results are exactly what `buildServer()` serves.

```ts
import { McpServer } from "@modelcontextprotocol/server";
import { registerMathTools } from "@johnhenry/math-plus-mcp";

const server = new McpServer({ name: "my-server", version: "1.0.0" });
registerMathTools(server); // once per server: a second call throws the SDK's duplicate-tool error
```

`@modelcontextprotocol/server` (^2.5.0) and `zod` (^4.2.0) are **peer dependencies**, so your app and this
package share one copy (needed for the `McpServer` you pass in to accept these tools' zod schemas). npm 7+, pnpm 8+ and Bun
install them for you; with Yarn, older pnpm or `legacy-peer-deps`, add them to your own dependencies.

Built on `@modelcontextprotocol/server` 2.x (zod 4). Tool names, schemas and
results are unchanged from the 1.x-SDK releases.

## What v1 does NOT do

- No matrix arguments *between* pipeline steps (e.g. matmul with a second
  operand) — the pipeline is unary-chain only.
- No ODE solving, Taylor series, or step-by-step derivations, though
  @johnhenry/math supports them — kept out of v1 to hold the tool list small
  and legible for agents; file an issue if you want one promoted.
- No HTTP/SSE transport — stdio only.
