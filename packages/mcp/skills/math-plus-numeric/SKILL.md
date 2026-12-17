---
name: math-plus-numeric
description: Workflows for the math-plus numeric tools, to solve a linear system, run a short matrix pipeline, and summarise a list of numbers, with guidance on validating results because the tools do not flag singular or mismatched inputs.
---

# Numeric tools in math-plus

Tools: `linalg_solve`, `tensor_pipeline`, `stats_summary`. All work on plain JSON numbers (64-bit floats),
all inputs are capped at 1,000,000 elements, and nothing is kept between calls. Read the `math-plus-mcp` skill
first for result format and general gotchas.

## linalg_solve

`{a: [[2,1],[4,3]], b: [5,9]}` returns `{x: [3, -1]}`: it solves A·x = b by LU with partial pivoting.

Validate your input yourself, because the tool does not:

- `a` must be square and `b` must have the same length as `a` has rows. A non-square `a` or a wrong-length `b`
  does not raise an error; it can return a meaningless vector or `null` entries.
- A singular matrix (for example `[[1,2],[2,4]]`) does not raise an error either, and the returned `x` is not a
  unique solution.
- Only rows of equal length are accepted (that one does error).

Verify after solving: multiply A by `x` yourself, or load each row into `symbolic_evaluate`
(`expression: "2*x1 + 1*x2"`, `variables: {x1: 3, x2: -1}`) and compare to `b`. A residual that is not near zero
means the system was singular or badly conditioned.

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

For anything the op list cannot express (matrix products, decompositions), say so; do not try to encode it.

## stats_summary

`{values: [2,4,4,4,5,5,7,9]}` returns count 8, mean 5, populationStd 2, sampleStd about 2.138, min 2, max 9,
median 4.5. `values` must hold at least one number. For one value, both standard deviations are 0.
Choose population or sample std on purpose and say which you reported.

## Error recovery

| Message | Fix |
|---------|-----|
| `Error: a rows must all have the same length` | pad or fix the ragged matrix |
| `Error: ... must be a non-empty 2-D array` | send at least one row with at least one number |
| `Error: unknown op "..." -- the closed op set is: ...` | pick a listed op |
| `Error: reshape requires a shape parameter` / `addScalar requires a scalar parameter` | add the missing field |
| `Error: axis N out of range for ndim M` | after a full reduction the result is a scalar; use a valid axis |
| `Error: cannot reshape N elements into [..]` | make the shape product equal N |
| `... exceeds the 1000000-element cap` | split the work into smaller calls |
