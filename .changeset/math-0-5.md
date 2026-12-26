---
"@johnhenry/math-plus-adapter-math": minor
"@johnhenry/math-plus-web": minor
"@johnhenry/math-plus-mcp": patch
"@johnhenry/math-plus-scalar-types": patch
---

The range for `@johnhenry/math` is now `^0.0.1 || ^0.5.0` (was `^0.0.1 || ^0.4.0`). As before, npm installs 0.0.1 on Node 24.

**Breaking in `math-plus-adapter-math`,** and so in the `adapterMath` of `math-plus-web`, with math 0.5.0:

- `linalg.solve` and `linalg.inv` throw `SingularMatrixError` for a singular matrix. `solve` used to return 0 for a component that is not determined, which is not a solution in general. `linalg.leastSquares(a, b)` still gives that answer.
- `linalg.solve`, `rank`, `pseudoInverse` and `conditionNumber` no longer depend on the scale of the matrix. A regular matrix of `1e-20`s had rank 0 and got zeros; it is now solved.
- `rank` of a nearly singular matrix can be higher, and its `pseudoInverse` can then have very large entries. For `[[1, 1], [1, 1 + 1e-13]]` the rank is 2 (was 1), and the entries are about `1e13` (were about `0.25`). `conditionNumber` goes up to about `1e15` for such a matrix.
- Singular vectors and eigenvectors can have the opposite sign.

The `rank` of `linalg_ops` in `math-plus-mcp` keeps its rule, a threshold of `1e-9`. Its symbolic tools get the fixes of math 0.5.0; `a sin(x)`, which was read as `asin(x)`, is now an error.
