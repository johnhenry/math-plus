# @johnhenry/math-plus-web

## 0.6.0

### Minor Changes

- 1b29188: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [1b29188]
  - @johnhenry/math-plus-adapter-math@0.4.0
  - @johnhenry/math-plus-data@0.2.0
  - @johnhenry/math-plus-fft@0.0.9
  - @johnhenry/math-plus-frame-arrow@0.3.0
  - @johnhenry/math-plus-image@0.0.5
  - @johnhenry/math-plus-signal@0.4.0
  - @johnhenry/math-plus-tensor-autograd@0.2.0
  - @johnhenry/math-plus-tensor-core@0.3.0
  - @johnhenry/math-plus-unit@0.0.4

## 0.5.0

### Minor Changes

- 7ad8958: The range for `@johnhenry/math` now also accepts 0.7: `^0.5.0 || ^0.6.0 || ^0.7.0`. With math 0.7, some results change.

  **`math-plus-adapter-math`,** and so the `adapterMath` of `math-plus-web`:

  - `linalg.rref` and `linalg.nullSpace` measure "zero" against the largest entry instead of using fixed thresholds. A regular matrix of `1e-20`s now has a null space of zeros only, and vectors that were missing for some matrices of low rank, also ordinary integers, are found.
  - `linalg.rank` gives a matrix and its transpose the same rank, the smaller one where they differed. `[[1, 0], [1, 1e-20]]` has rank 1 (was 2). It is also too high less often for computed matrices, such as a projection `I - QQᵀ`. `linalg.pseudoInverse` and `linalg.conditionNumber` are unchanged and can disagree with it for such a matrix.

  **`math-plus-mcp`:** `symbolic_simplify` repeats its steps until nothing changes, so the text of some results differs: `(x*z)/(x/y)` gives `y*z` (was `z*y`). Expressions nested about 30 levels deep can still change on a second call. The `rank` of `linalg_ops` keeps its own rule.

### Patch Changes

- Updated dependencies [7ad8958]
  - @johnhenry/math-plus-adapter-math@0.3.0
  - @johnhenry/math-plus-fft@0.0.8
  - @johnhenry/math-plus-signal@0.3.4

## 0.4.1

### Patch Changes

- Updated dependencies [64cb7d9]
- Updated dependencies [e55c3e7]
- Updated dependencies [97b5f34]
  - @johnhenry/math-plus-data@0.1.0
  - @johnhenry/math-plus-adapter-math@0.2.0
  - @johnhenry/math-plus-signal@0.3.3
  - @johnhenry/math-plus-frame-arrow@0.2.0
  - @johnhenry/math-plus-fft@0.0.7

## 0.4.0

### Minor Changes

- 63f3823: The range for `@johnhenry/math` is now `^0.0.1 || ^0.5.0` (was `^0.0.1 || ^0.4.0`). As before, npm installs 0.0.1 on Node 24.

  **Breaking in `math-plus-adapter-math`,** and so in the `adapterMath` of `math-plus-web`, with math 0.5.0:

  - `linalg.solve` and `linalg.inv` throw `SingularMatrixError` for a singular matrix. `solve` used to return 0 for a component that is not determined, which is not a solution in general. `linalg.leastSquares(a, b)` still gives that answer.
  - `linalg.solve`, `rank`, `pseudoInverse` and `conditionNumber` no longer depend on the scale of the matrix. A regular matrix of `1e-20`s had rank 0 and got zeros; it is now solved.
  - `rank` of a nearly singular matrix can be higher, and its `pseudoInverse` can then have very large entries. For `[[1, 1], [1, 1 + 1e-13]]` the rank is 2 (was 1), and the entries are about `1e13` (were about `0.25`). `conditionNumber` goes up to about `1e15` for such a matrix.
  - Singular vectors and eigenvectors can have the opposite sign.

  The `rank` of `linalg_ops` in `math-plus-mcp` keeps its rule, a threshold of `1e-9`. Its symbolic tools get the fixes of math 0.5.0; `a sin(x)`, which was read as `asin(x)`, is now an error.

### Patch Changes

- Updated dependencies [a81f07a]
- Updated dependencies [269f897]
- Updated dependencies [63f3823]
  - @johnhenry/math-plus-frame-arrow@0.1.2
  - @johnhenry/math-plus-adapter-math@0.1.0
  - @johnhenry/math-plus-fft@0.0.6
  - @johnhenry/math-plus-signal@0.3.2

## 0.3.0

### Minor Changes

- a269229: **Breaking:** `frameArrow`, `@johnhenry/math-plus-web/frame-arrow` and the bundles now contain `@johnhenry/math-plus-frame-arrow` 0.1.0 and its breaking changes. For example, `select`, `drop` and `rename` throw for a column that does not exist, `concat` throws when the frames do not have the same columns with the same types, and a timestamp inside a list or struct reads as a `bigint`. That release also fixes several wrong results. Read the section 0.1.0 of the [changelog of frame-arrow](https://github.com/johnhenry/math-plus/blob/main/packages/frame-arrow/CHANGELOG.md) before you update.

### Patch Changes

- a2e4454: `dist/bundle/LICENSES.txt` now carries the licence text of a bundled package whose licence file is not named `LICENSE*` or `COPYING*`: `MIT-LICENSE.txt`, `LICENSE-MIT`, `UNLICENSE` and similar spellings are found. The `@johnhenry/iteration` entry used to say the package ships no licence file; it now holds that package's MIT notice. A package with more than one licence file gets each text, in file-name order.
- Updated dependencies [6fc125b]
- Updated dependencies [30a8962]
- Updated dependencies [d319290]
- Updated dependencies [df724a7]
- Updated dependencies [e80cc71]
- Updated dependencies [916a4ee]
- Updated dependencies [c54b4a2]
- Updated dependencies [e6fdae5]
- Updated dependencies [ea1edfb]
- Updated dependencies [b3f9740]
- Updated dependencies [9071b17]
- Updated dependencies [959ad01]
- Updated dependencies [259a4b4]
- Updated dependencies [0901ae3]
- Updated dependencies [c42cd2e]
- Updated dependencies [024254d]
- Updated dependencies [573175b]
- Updated dependencies [a514926]
- Updated dependencies [26ed8ed]
- Updated dependencies [019a555]
- Updated dependencies [abdfd9d]
  - @johnhenry/math-plus-adapter-math@0.0.6
  - @johnhenry/math-plus-data@0.0.5
  - @johnhenry/math-plus-tensor-core@0.2.2
  - @johnhenry/math-plus-frame-arrow@0.1.0
  - @johnhenry/math-plus-tensor-autograd@0.1.5
  - @johnhenry/math-plus-fft@0.0.5
  - @johnhenry/math-plus-signal@0.3.1

## 0.2.0

### Minor Changes

- d40c1ef: Add the `data` namespace: `Dataset` and `fromAsync` from `@johnhenry/math-plus-data` (async pipelines with shuffle, epochs, prefetch, mapConcurrent and fold), as `data` in the one-import entry, as `./data` and as a self-contained `./bundle/data` file. Browser and Worker panes can now stream a dataset without Node.

## 0.1.0

### Minor Changes

- 64c970d: New package: one browser/Worker entry for fft, signal, unit, image, tensor-core, tensor-autograd, adapter-math and frame-arrow, plus self-contained single-file ESM bundles (`@johnhenry/math-plus-web/bundle/*`, no import specifiers, run offline from a Blob URL) and a per-package size table (`dist/bundle/sizes.json`, README).
