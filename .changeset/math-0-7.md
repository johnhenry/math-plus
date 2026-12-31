---
"@johnhenry/math-plus-adapter-math": minor
"@johnhenry/math-plus-mcp": minor
"@johnhenry/math-plus-scalar-types": patch
"@johnhenry/math-plus-web": minor
---

The range for `@johnhenry/math` now also accepts 0.7: `^0.5.0 || ^0.6.0 || ^0.7.0`. With math 0.7, some results change.

**`math-plus-adapter-math`,** and so the `adapterMath` of `math-plus-web`:

- `linalg.rref` and `linalg.nullSpace` measure "zero" against the largest entry instead of using fixed thresholds. A regular matrix of `1e-20`s now has a null space of zeros only, and vectors that were missing for some matrices of low rank, also ordinary integers, are found.
- `linalg.rank` gives a matrix and its transpose the same rank, the smaller one where they differed. `[[1, 0], [1, 1e-20]]` has rank 1 (was 2). It is also too high less often for computed matrices, such as a projection `I - QQᵀ`. `linalg.pseudoInverse` and `linalg.conditionNumber` are unchanged and can disagree with it for such a matrix.

**`math-plus-mcp`:** `symbolic_simplify` repeats its steps until nothing changes, so the text of some results differs: `(x*z)/(x/y)` gives `y*z` (was `z*y`). Expressions nested about 30 levels deep can still change on a second call. The `rank` of `linalg_ops` keeps its own rule.
