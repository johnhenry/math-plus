# math-plus tool behaviours

Observed from the server code and its tests. Argument names are exact.

## Symbolic tools

All take `expression` (string). Output objects have `text` (re-parseable) and `latex`.

| Tool | Arguments | Success output |
|------|-----------|----------------|
| `symbolic_parse` | `expression` | `{text, latex, freeVariables: string[]}` |
| `symbolic_simplify` | `expression` | `{text, latex}` |
| `symbolic_differentiate` | `expression`, `variable` (default `"x"`) | `{text, latex}` |
| `symbolic_integrate` | `expression`, `variable` (default `"x"`), optional `lower`, `upper` | indefinite: `{text, latex}` with no `+C`; definite: `{value: number}` |
| `symbolic_solve` | `expression`, `variable` (default `"x"`) | `{solutions: [{text, latex}, ...]}` |
| `symbolic_evaluate` | `expression`, `variables` (record of name to number, default `{}`) | `{value: number or null}` |

### Error strings you may see

- Bad syntax from the parser, for example `Error: Unexpected token at 2: *2)(`.
- `Error: provide both lower and upper for a definite integral, or neither`.
- `Error: expression may contain at most one '='` (solve).
- `Error: solve: expression is not a polynomial in "x" of degree <= 6.` (solve; also raised when the equation
  does not contain a polynomial in the chosen variable, or has symbolic coefficients).
- `Error: This expression cannot be integrated by the elementary rules implemented.`
- `Error: log() expects 2 arguments (base, x), got 1` (evaluate).

### Equation forms for `symbolic_solve`

- `x^2 = 4` is rewritten to `(x^2) - (4)` before parsing.
- `x^2 - 4` is read as `x^2 - 4 = 0`.
- Real roots only: `x^2 + 1` returns an empty `solutions` list.

## Numeric tools

| Tool | Arguments | Success output |
|------|-----------|----------------|
| `linalg_solve` | `a` (number[][]), `b` (number[]) | `{x: number[]}` |
| `tensor_pipeline` | `data` (number[][]), `ops` (up to 16 steps) | `{shape: number[], result}` (a scalar for shape `[]`) |
| `stats_summary` | `values` (1 to 1,000,000 numbers) | `{count, mean, populationStd, sampleStd, min, max, median}` |

`tensor_pipeline` op names, exactly: `sum`, `mean`, `min`, `max`, `abs`, `exp`, `log`, `sqrt`, `neg`,
`transpose`, `reshape`, `addScalar`, `mulScalar`. Step fields: `op`, optional `axis` (integer), `scalar`,
`shape` (integers). `reshape` needs `shape`; `addScalar` and `mulScalar` need `scalar`; the reductions
(`sum`, `mean`, `min`, `max`) reduce everything when `axis` is omitted.

Errors: unknown op (`Error: unknown op "..." -- the closed op set is: ...`), missing `shape`/`scalar`,
`axis N out of range for ndim M`, `cannot reshape N elements into [..]`, rows of different length, empty
matrix, and `... exceeds the 1000000-element cap`.
