---
name: math-plus-mcp
description: Use the math-plus MCP server for exact symbolic math (parse, simplify, differentiate, integrate, solve, evaluate) and small guarded numeric jobs (linear systems, matrix pipelines, descriptive statistics). Start here to decide when to call it, which tool to pick, and how to read its results.
---

# math-plus MCP server

Nine stateless tools over the `@johnhenry/math` symbolic engine and `@johnhenry/math-plus` tensor code. Every
tool takes structured input and returns JSON text. Nothing runs arbitrary code: expressions go through a closed
parser, and numeric work uses a fixed list of named operations.

## When to use it

Use it whenever the answer must be exact or checkable and you would otherwise do the algebra token by token:
derivatives, integrals, polynomial roots, simplification, or a linear system. Do not use it for plain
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
| Solve A·x = b | `linalg_solve` | Square `a`, vector `b` |
| Run a short matrix pipeline | `tensor_pipeline` | Closed op list, at most 16 steps |
| Mean, std, median, min, max | `stats_summary` | Non-empty list of numbers |

Details and examples: `skills/math-plus-symbolic` for the six symbolic tools, `skills/math-plus-numeric` for the
three numeric ones. Exact behaviours and error strings are in `references/tool-behaviours.md` in this skill.

## Reading results

- Success: a single text block holding pretty-printed JSON. Parse it.
- Failure: the text starts with `Error: ` and `isError` is true. These are tool results, not protocol errors,
  so you can read the message and retry with a fix.
- Input that does not match the schema (wrong type, empty `values`) is rejected by the protocol layer before
  the tool runs; the message wording comes from the SDK.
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
- The same `null` appears inside `tensor_pipeline` and `linalg_solve` results for NaN entries.
- There is no implicit multiplication: write `2*x`, not `2x`.
- `log` takes two arguments, `log(base, x)`. Natural log is `ln(x)`. Constants `pi` and `e` exist.
- `linalg_solve` does not check that the matrix is square, nonsingular, or that `b` matches. See the numeric
  skill for how to verify a result.
- The numeric tools cap inputs at 1,000,000 elements and error out beyond that.

## Limits (do not promise more)

- Stateless: nothing carries over between calls; pass everything each time.
- `symbolic_solve` handles polynomials up to degree 6 only. Trig, exponential, or symbolic-coefficient
  equations error out.
- `symbolic_integrate` only knows elementary rules and errors on integrals it cannot do (for example
  `exp(x^2)`).
- Numeric tools work on real numbers (`f64`) in 2-D arrays; there is no complex or higher-rank input.
