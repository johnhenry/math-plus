---
name: math-plus-mcp
description: Use the math-plus MCP server for exact symbolic math (parse, simplify, differentiate, integrate, solve, evaluate, limits, Taylor series, expand, factor, substitute, linear systems) and small guarded numeric jobs (matrix operations, matrix pipelines, descriptive statistics). Start here to decide when to call it, which tool to pick, and how to read its results.
---

# math-plus MCP server

Sixteen stateless tools over the `@johnhenry/math` symbolic engine and `@johnhenry/math-plus` tensor code. Every
tool takes structured input and returns JSON text (also as `structuredContent`). Nothing runs arbitrary code: expressions go through a closed
parser, and numeric work uses a fixed list of named operations.

## When to use it

Use it whenever the answer must be exact or checkable and you would otherwise do the algebra token by token:
derivatives, integrals, limits, series, polynomial roots, factoring, simplification, or a linear system. Do not use it for plain
arithmetic you can do reliably yourself, or for anything outside its closed capabilities (see "Limits").

## Tools

| Need | Tool | Notes |
|------|------|-------|
| Check/normalize an expression, list its variables | `symbolic_parse` | Run first on anything you typed by hand |
| Simplify exactly | `symbolic_simplify` | Conservative: does not expand or apply trig identities |
| Derivative | `symbolic_differentiate` | `variable` defaults to `x` |
| Antiderivative or definite integral | `symbolic_integrate` | Give both `lower` and `upper`, or neither |
| Solve an equation | `symbolic_solve` | Polynomials of degree 6 or less, real solutions |
| Plug in numbers | `symbolic_evaluate` | `variables` maps names to numbers |
| Limit | `symbolic_limit` | Numeric, usually about 6 digits; `point` is a number or `"inf"`/`"-inf"` |
| Taylor polynomial | `symbolic_taylor` | Order 0 to 10; stops early when derivatives get too large |
| Expand products and small powers | `symbolic_expand` | Powers above 8 and expansions over about 300 terms are refused |
| Factor a polynomial | `symbolic_factor` | One variable, numeric coefficients |
| Replace a variable by an expression | `symbolic_substitute` | Then simplifies |
| Solve linear equations together | `symbolic_solve_system` | One equation per variable, linear only |
| Solve A·x = b | `linalg_solve` | Square `a`, vector `b`; refuses singular input |
| det, rank, inverse, matrix product | `linalg_ops` | `op` is `det`, `rank`, `inv` or `matmul` |
| Run a short matrix pipeline | `tensor_pipeline` | Closed op list, at most 16 steps |
| Mean, std, median, min, max | `stats_summary` | Non-empty list of numbers |

Details and examples: `skills/math-plus-symbolic` for the twelve symbolic tools, `skills/math-plus-numeric` for the
four numeric ones. Exact behaviours and error strings are in `references/tool-behaviours.md` in this skill.

## Reading results

- Success: a single text block holding pretty-printed JSON. Parse it.
- Failure: the text starts with `Error: ` and `isError` is true. These are tool results, not protocol errors,
  so you can read the message and retry with a fix.
- Input that does not match the schema (wrong type, empty `values`) is rejected by the protocol layer before
  the tool runs; the message wording comes from the SDK.
- Every success also carries the same object as `structuredContent`; read whichever your client exposes.
- Symbolic results come as `{text, latex}`. `text` can be fed straight back into any symbolic tool, so chain
  calls by passing `text`, not `latex`.

## Typical workflow

1. `symbolic_parse` your expression. If it errors, fix the syntax before doing anything else.
2. Call the operation tool (`symbolic_differentiate`, `symbolic_solve`, ...).
3. Verify with `symbolic_evaluate` at one or two concrete points (see the symbolic skill for recipes).
4. Report the `text` form, and `latex` only if the user wants typeset math.

Example: "differentiate x^3 and check at x = 2". Call `symbolic_differentiate` with `{expression: "x^3"}` to get
`3*x^2`, then `symbolic_evaluate` with `{expression: "3*x^2", variables: {x: 2}}` to get `12`.

## Gotchas that cost people time

- `symbolic_evaluate` returns `{"value": null}` rather than an error when the result is not a finite number:
  a variable you forgot to supply, division by zero, `sqrt` of a negative. Treat `null` as "check your inputs".
- The same `null` appears wherever a result is not a finite number: inside `tensor_pipeline` results (for
  example `sqrt` of a negative), and as the `value` of `symbolic_limit` when the limit diverges or cannot be found.
  `null` is the one convention for NaN and infinity in every tool.
- There is no implicit multiplication: write `2*x`, not `2x`.
- `log` takes two arguments, `log(base, x)`. Natural log is `ln(x)`. Constants `pi` and `e` exist.
- `linalg_solve` and `linalg_ops` error on a non-square matrix, a wrong-length `b`, and singular or
  ill-conditioned input (smallest LU pivot at or below 1e-10 of the largest entry). That error is the answer:
  report that the system has no unique solution rather than retrying.
- `symbolic_limit` is numeric. A divergent limit shows as `null` or a huge number such as `1000000`, but `null` only
  means "no finite value found" (`x*sin(1/x)` at 0 is really 0 and gives `null`). A two-sided limit whose sides differ
  (`abs(x)/x` at 0, `1/x` at 0) is an error naming both sides, and so is an oscillating expression (`cos(1/x)`).
- `symbolic_taylor` errors where the function is not smooth (`abs(x)` about 0) instead of returning a polynomial.
- Size guards on the newer tools: expressions over 2000 characters, 1000 nodes or nesting depth 300, `sum`/
  `product` ranges over 1000 iterations, and anything still too expensive after 5 seconds are errors, not hangs.
- The numeric tools cap inputs at 1,000,000 elements and error out beyond that; `linalg_solve` also stops at 500 x 500,
  and `symbolic_evaluate` / definite `symbolic_integrate` refuse a `sum`/`product` that would iterate millions of times.

## Limits (do not promise more)

- Stateless: nothing carries over between calls; pass everything each time.
- `symbolic_solve` handles polynomials up to degree 6 only. Trig, exponential, or symbolic-coefficient
  equations error out.
- `symbolic_integrate` only knows elementary rules and errors on integrals it cannot do (for example
  `exp(x^2)`).
- Numeric tools work on real numbers (`f64`) in 2-D arrays; there is no complex or higher-rank input.
  `linalg_ops` accepts matrices up to 100 x 100.
- `symbolic_solve_system` is linear only; `symbolic_factor` is univariate with numeric coefficients;
  `symbolic_taylor` gives decimal coefficients (`0.0390625*x^4`), not always exact fractions.
