# math-plus tool behaviours

Observed from the server code and its tests. Argument names are exact. Every tool returns its object as JSON text
and as `structuredContent`; `NaN` and infinities are `null` in both.

## Symbolic tools

All but `symbolic_solve_system` take `expression` (string). Output objects have `text` (re-parseable) and `latex`.

| Tool | Arguments | Success output |
|------|-----------|----------------|
| `symbolic_parse` | `expression` | `{text, latex, freeVariables: string[]}` |
| `symbolic_simplify` | `expression` | `{text, latex}` |
| `symbolic_differentiate` | `expression`, `variable` (default `"x"`) | `{text, latex}` |
| `symbolic_integrate` | `expression`, `variable` (default `"x"`), optional `lower`, `upper` | indefinite: `{text, latex}` with no `+C`; definite: `{value: number}` |
| `symbolic_solve` | `expression`, `variable` (default `"x"`) | `{solutions: [{text, latex}, ...]}` |
| `symbolic_evaluate` | `expression`, `variables` (record of name to number, default `{}`) | `{value: number or null}` |
| `symbolic_limit` | `expression`, `variable` (default `"x"`), `point` (number, `"inf"` or `"-inf"`), `direction` (`"left"`, `"right"`, `"both"`; default `"both"`) | `{value: number or null}` |
| `symbolic_taylor` | `expression`, `variable` (default `"x"`), `center` (default 0), `order` (integer 0 to 10, default 4) | `{text, latex}` |
| `symbolic_expand` | `expression` | `{text, latex}` |
| `symbolic_factor` | `expression`, `variable` (default `"x"`) | `{text, latex}` |
| `symbolic_substitute` | `expression`, `variable` (default `"x"`), `replacement` (expression string) | `{text, latex}` |
| `symbolic_solve_system` | `equations` (1 to 20 strings, `lhs = rhs` or zero-equals), `variables` (1 to 20 distinct names) | `{solution: {name: number or null}}` |

### Limits of the newer symbolic tools (all enforced before any work)

Expression at most 2000 characters, 1000 nodes and depth 300 (`replacement` too). `sum`/`product` need numeric
constant bounds and at most 1000 iterations in total. `symbolic_expand`: estimated result at most 300 terms.
`symbolic_substitute`: estimated result at most 20000 nodes. `symbolic_taylor`: every derivative at most 10000 nodes.
A computation that passes these but runs longer than 5 seconds, or needs more than 256 MB, is stopped:
`Error: computation stopped after 5000 ms: ...`. Messages begin `Error: expression is too long`, `... is too large`,
`... is too deeply nested`, `Error: a sum would iterate N times; the limit is 1000`.

### Error strings you may see

- Bad syntax from the parser, for example `Error: Unexpected token at 2: *2)(`.
- `Error: provide both lower and upper for a definite integral, or neither`.
- `Error: expression may contain at most one '='` (solve).
- `Error: solve: expression is not a polynomial in "x" of degree ≤ 6.` (solve; also raised when the equation
  does not contain a polynomial in the chosen variable, or has symbolic coefficients).
- `Error: This expression cannot be integrated by the elementary rules implemented.`
- `Error: log() expects 2 arguments (base, x), got 1` (evaluate).
- `Error: the one-sided limits differ (left = -1, right = 1), so the two-sided limit does not exist; ask for direction "left" or "right"` (limit).
- `Error: the expression oscillates as x approaches 0 from the right, so the limit does not exist (...) ...` and `Error: the numerical limit (V) disagrees with the expression's own values from the left, which settle near W; ...` (limit).
- `Error: the expression is not smooth at x = 0: its derivative of order N is A just left of the center and B just right of it ...` and `Error: the expression also contains y; symbolic_taylor expands in x only, ...` (taylor).
- `Error: the series has a non-finite coefficient at order N (...)` and `Error: the derivative of order N has M nodes (the limit is 10000); this expression only supports orders up to K here, ...` (taylor).
- `Error: expanding this would produce about 1.3e+3 terms, over the 300 limit; expand it in smaller pieces` (expand).
- `Error: solveSystem: equation 0 ("x*y - 5") is not linear in [x, y].`, `Error: solveSystem: the system is singular (rank 1 < 2 variables) and has no unique solution.`, `Error: solveSystem: expected 2 equations for 2 variables, got 1.`, `Error: variables must be distinct` (solve_system).

### Equation forms for `symbolic_solve`

- `x^2 = 4` is rewritten to `(x^2) - (4)` before parsing.
- `x^2 - 4` is read as `x^2 - 4 = 0`.
- Real roots only: `x^2 + 1` returns an empty `solutions` list.

## Numeric tools

| Tool | Arguments | Success output |
|------|-----------|----------------|
| `linalg_solve` | `a` (number[][], square), `b` (number[], one per row) | `{x: number[], residualNorm: number}` |
| `linalg_ops` | `op` (`det`, `rank`, `inv`, `matmul`), `a` (number[][]), `b` (number[][], only for `matmul`) | `det`: `{value}`; `rank`: `{rank}`; `inv`: `{inverse}`; `matmul`: `{shape, result}` |
| `tensor_pipeline` | `data` (number[][]), `ops` (up to 16 steps) | `{shape: number[], result}` (a scalar for shape `[]`) |
| `stats_summary` | `values` (1 to 1,000,000 numbers) | `{count, mean, populationStd, sampleStd, min, max, median}` |

`tensor_pipeline` op names, exactly: `sum`, `mean`, `min`, `max`, `abs`, `exp`, `log`, `sqrt`, `neg`,
`transpose`, `reshape`, `addScalar`, `mulScalar`. Step fields: `op`, optional `axis` (integer), `scalar`,
`shape` (integers). `reshape` needs `shape`; `addScalar` and `mulScalar` need `scalar`; the reductions
(`sum`, `mean`, `min`, `max`) reduce everything when `axis` is omitted.

`linalg_solve` and `linalg_ops` errors: `a must be a non-empty 2-D array`, `a rows must all have the same length`,
`a must be square, got R x C`, `b must have N entries (one per row of a), got M`, `a is singular or too
ill-conditioned (...)` (smallest LU pivot at or below 1e-10 of the largest entry, or backward error above 1e-8),
`matmul requires b`, `matmul needs a's column count to equal b's row count, got X and Y`, and a dimension over 100
for `linalg_ops` (500 for `linalg_solve`: `a is 501 x 501; linalg_solve accepts at most 500 x 500`).

Errors: unknown op (`Error: unknown op "..." -- the closed op set is: ...`), missing `shape`/`scalar`,
`axis N out of range for ndim M`, `cannot reshape N elements into [..]`, rows of different length, empty
matrix, and `... exceeds the 1000000-element cap`.
