---
name: math-plus-numeric
description: Workflows for the math-plus numeric tools, to solve a linear system, take a determinant, rank, inverse or matrix product, run a short matrix pipeline, and summarise a list of numbers, including how the tools refuse singular or mismatched input.
---

# Numeric tools in math-plus

Tools: `linalg_solve`, `linalg_ops`, `tensor_pipeline`, `stats_summary`. All work on plain JSON numbers (64-bit
floats), all inputs are capped at 1,000,000 elements (`linalg_ops` at 100 x 100), and nothing is kept between
calls. Read the `math-plus-mcp` skill first for result format and general gotchas. For linear equations written
as text (`2*x + y = 5`), `symbolic_solve_system` in the symbolic skill is the alternative.

## linalg_solve

`{a: [[2,1],[4,3]], b: [5,9]}` returns `{x: [3, -1], residualNorm: 0}`: it solves A·x = b by LU with partial
pivoting in 64-bit floats (`{a: [[3]], b: [1]}` gives `0.3333333333333333`). `residualNorm` is the 2-norm of
A·x - b; a value near 0 relative to `b` means `x` satisfies the system.

The tool validates its input and answers with an error, which is the answer, not something to retry around:

| Input | Error |
|-------|-------|
| `a` empty | `Error: a must be a non-empty 2-D array` |
| ragged rows | `Error: a rows must all have the same length` |
| not square, e.g. 2 x 3 | `Error: a must be square, got 2 x 3` |
| `b` of the wrong length | `Error: b must have 2 entries (one per row of a), got 3` |
| singular, e.g. `[[1,2],[2,4]]` | `Error: a is singular or too ill-conditioned (smallest pivot 0.00e+0 is not above 1e-10 times the largest entry); the system has no unique, numerically trustworthy solution` |

The singularity test is relative to the size of the matrix: after scaling so its largest entry is about 1, the
smallest LU pivot must exceed `1e-10`. So `[[1,0],[0,1e-11]]` is refused, `[[1,0],[0,1e-9]]` is accepted (and
returns `x = [1, 999999999.9999999]`, the right answer for that matrix), and a well-conditioned matrix of tiny
entries such as `[[1e-20,0],[0,2e-20]]` is accepted (`x = [1, 0.5]`). Accepting does not certify accuracy: a
condition number near `1e9` still loses about 9 digits.

A system larger than 500 x 500 is refused up front (`Error: a is 501 x 501; linalg_solve accepts at most 500 x 500`).
The refusal is about conditioning of the matrix as given, not about whether a solution exists: `[[1,0],[0,1e-11]]` is
solvable by hand, and so is `[[1,1],[1e-12,-1e-12]]` (the second row only has a different scale), but both are refused.
When the cause is one equation written in much smaller units than the others, divide that row and its entry of `b` by
the row's largest entry and call again (`[[1,1],[1,-1]]` with `b = [2, 0]` gives `x = [1, 1]`). Badly scaled
columns (an unknown measured in very different units) need a change of units for that unknown instead.

When a system is refused, say that it has no unique solution (or is numerically unstable); do not invent one. A
square matrix of full rank is the only thing it will solve. For an over- or under-determined system, use
`linalg_ops` `rank` to see why, but there is no least-squares tool here.

## linalg_ops

`{op, a, b?}` with `a` (and `b` for `matmul`) as `number[][]`, each dimension at most 100.

| `op` | Result | Example |
|------|--------|---------|
| `det` | `{value}` | `[[1,2],[3,4]]` gives `-2`; `[[1,2],[2,4]]` gives `0` (not an error) |
| `rank` | `{rank}` | `[[1,2],[2,4]]` gives `1`; `[[1,2,3],[4,5,6]]` gives `2` (rectangular is fine) |
| `inv` | `{inverse}` | `[[4,7],[2,6]]` gives `[[0.6000000000000001,-0.7000000000000001],[-0.2,0.4]]` |
| `matmul` | `{shape, result}` | `[[1,2],[3,4]]` times `[[5,6],[7,8]]` gives `[[19,22],[43,50]]`, shape `[2,2]` |

- `det` and `inv` need a square `a` (`Error: a must be square, got 2 x 3`); `inv` refuses singular or
  ill-conditioned input with the same message and rule as `linalg_solve`; an all-zero matrix gives `... (every entry
  is zero) ...`. `rank` is a numerical rank (row reduction with a `1e-9` threshold after scaling), so it is scale
  independent: `[[1e-10,0],[0,1e-10]]` has rank 2.
- `matmul` needs `b` (`Error: matmul requires b`) and a's column count equal to b's row count (`Error: matmul needs
  a's column count to equal b's row count, got 2 and 1`). Floating-point results print with their full noise
  (`0.6000000000000001`); round before quoting.
- A matrix over 100 in either dimension errors with `... the largest accepted dimension is 100`.

## tensor_pipeline

Input is a 2-D `data` array plus up to 16 `ops` applied in order. The op names are a closed set: `sum`, `mean`,
`min`, `max`, `abs`, `exp`, `log`, `sqrt`, `neg`, `transpose`, `reshape`, `addScalar`, `mulScalar`.
Any other name errors with the list of valid ones.

- Reductions (`sum`, `mean`, `min`, `max`): omit `axis` to reduce to a scalar, or pass `axis` (0 reduces down
  the rows, 1 across the columns).
- `reshape` needs `shape` (integers whose product equals the element count). `addScalar` and `mulScalar`
  need `scalar`.
- The result is `{shape, result}`. A scalar has `shape: []` and a bare number as `result`.
- Domain problems (`log` of a non-positive, `sqrt` of a negative) produce `null` entries rather than errors.

Example: column sums of the transpose-times-ten of `[[1,2],[3,4]]`:
`ops: [{op: "transpose"}, {op: "mulScalar", scalar: 10}, {op: "sum", axis: 0}]` gives `{shape: [2], result: [30, 70]}`.

For a matrix product, use `linalg_ops` `matmul`. For anything the op list cannot express (decompositions, norms),
say so; do not try to encode it.

## stats_summary

`{values: [2,4,4,4,5,5,7,9]}` returns count 8, mean 5, populationStd 2, sampleStd about 2.138, min 2, max 9,
median 4.5. `values` must hold at least one number. For one value, both standard deviations are 0.
Choose population or sample std on purpose and say which you reported.

## Error recovery

| Message | Fix |
|---------|-----|
| `Error: a rows must all have the same length` | pad or fix the ragged matrix |
| `Error: ... must be a non-empty 2-D array` | send at least one row with at least one number |
| `Error: a must be square, got R x C` | `linalg_solve`, `det`, `inv` need a square matrix |
| `Error: b must have N entries (one per row of a), got M` | fix the length of `b` |
| `Error: a is singular or too ill-conditioned ...` | no unique solution or inverse; report that |
| `Error: unknown op "..." -- the closed op set is: ...` | pick a listed op |
| `Error: reshape requires a shape parameter` / `addScalar requires a scalar parameter` | add the missing field |
| `Error: axis N out of range for ndim M` | after a full reduction the result is a scalar; use a valid axis |
| `Error: cannot reshape N elements into [..]` | make the shape product equal N |
| `... exceeds the 1000000-element cap` | split the work into smaller calls |
