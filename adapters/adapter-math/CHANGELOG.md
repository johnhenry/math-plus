# @johnhenry/math-plus-adapter-math

## 0.4.0

### Minor Changes

- 1b29188: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [1b29188]
  - @johnhenry/math-plus-frame-arrow@0.3.0
  - @johnhenry/math-plus-tensor-compile@0.2.0
  - @johnhenry/math-plus-tensor-core@0.3.0

## 0.3.0

### Minor Changes

- 7ad8958: The range for `@johnhenry/math` now also accepts 0.7: `^0.5.0 || ^0.6.0 || ^0.7.0`. With math 0.7, some results change.

  **`math-plus-adapter-math`,** and so the `adapterMath` of `math-plus-web`:

  - `linalg.rref` and `linalg.nullSpace` measure "zero" against the largest entry instead of using fixed thresholds. A regular matrix of `1e-20`s now has a null space of zeros only, and vectors that were missing for some matrices of low rank, also ordinary integers, are found.
  - `linalg.rank` gives a matrix and its transpose the same rank, the smaller one where they differed. `[[1, 0], [1, 1e-20]]` has rank 1 (was 2). It is also too high less often for computed matrices, such as a projection `I - QQᵀ`. `linalg.pseudoInverse` and `linalg.conditionNumber` are unchanged and can disagree with it for such a matrix.

  **`math-plus-mcp`:** `symbolic_simplify` repeats its steps until nothing changes, so the text of some results differs: `(x*z)/(x/y)` gives `y*z` (was `z*y`). Expressions nested about 30 levels deep can still change on a second call. The `rank` of `linalg_ops` keeps its own rule.

## 0.2.0

### Minor Changes

- e55c3e7: The range for `@johnhenry/math` is now `^0.5.0 || ^0.6.0` (was `^0.0.1 || ^0.5.0`), so Node 24 gets the same results as Node 26. npm used to install math 0.0.1 on Node 24, because later versions ask for Node 26. With it, `linalg.solve` and `linalg.inv` returned numbers for a singular matrix, `rank` depended on the scale, and the symbolic tools of `math-plus-mcp` read `a sin(x)` as `asin(x)`.

  math 0.6 is now accepted. An app that has math 0.6 itself shares its copy with these packages, so `error instanceof SingularMatrixError` works across them.

  **On Node 24:** the changes of `math-plus-adapter-math` 0.1.0 now apply there too, so `linalg.solve` and `linalg.inv` throw `SingularMatrixError`. The packages work, but npm prints an `EBADENGINE` warning for `@johnhenry/math`. This includes `math-plus-signal`, which gets math through `math-plus-scalar-types`; its results are the same. If you use npm's `engine-strict`, the install stops: use Node 26, or stay on the previous versions. Yarn 1 refuses the previous versions on Node 24 already.

  An existing lockfile keeps the old copy until you update these packages.

### Patch Changes

- Updated dependencies [97b5f34]
  - @johnhenry/math-plus-frame-arrow@0.2.0

## 0.1.0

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
  - @johnhenry/math-plus-frame-arrow@0.1.2

## 0.0.6

### Patch Changes

- 6fc125b: Accept the current releases of the sibling libraries: `@johnhenry/math` is now `^0.0.1 || ^0.4.0` (was `^0.0.1`, which only matched 0.0.1), and in `math-plus-data` `@johnhenry/iteration` is now `^0.0.0 || ^0.3.0`. On Node 26 or later, a fresh install gets math 0.4.0 and iteration 0.3.0, so `instanceof` works across a shared copy and tools such as `symbolic_simplify` include the newer math fixes. Both newer releases declare `engines.node >= 26`; the older alternative is kept for Node 24. An existing lockfile keeps the old copy until you update it.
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
  - @johnhenry/math-plus-tensor-core@0.2.2
  - @johnhenry/math-plus-frame-arrow@0.1.0

## 0.0.5

### Patch Changes

- d122aef: Published declarations no longer import `./x.ts` (closes #157). tsc's `rewriteRelativeImportExtensions` rewrites `.ts` specifiers to `.js` in emitted JS but not in emitted `.d.ts`, so `dist/*.d.ts` referenced files that aren't in the package, and Deno's type check failed on them. Every package's build now runs `scripts/rewrite-dts-extensions.mjs` after `tsc`:

  - relative `.ts` / `.mts` / `.cts` specifiers in `dist/**/*.d.ts` become `.js` / `.mjs` / `.cjs` (as in laya-js),
  - each `dist/*.js` with a declaration file starts with `// @ts-self-types="./x.d.ts"` (after the `#!` line of a bin), so Deno finds the types when it loads `dist/` as plain files or from a URL instead of through `npm:`. Source maps are shifted by the inserted line.

  No runtime change. The manifest drift test checks every built `dist/` for both.

- Updated dependencies [d122aef]
  - @johnhenry/math-plus-frame-arrow@0.0.5
  - @johnhenry/math-plus-tensor-compile@0.1.3
  - @johnhenry/math-plus-tensor-core@0.2.1

## 0.0.4

### Patch Changes

- Updated dependencies [f68063d]
- Updated dependencies [71fa3f0]
  - @johnhenry/math-plus-tensor-core@0.2.0
  - @johnhenry/math-plus-frame-arrow@0.0.4
  - @johnhenry/math-plus-tensor-compile@0.1.2

## 0.0.3

### Patch Changes

- Updated dependencies [739e3be]
  - @johnhenry/math-plus-tensor-core@0.1.2
  - @johnhenry/math-plus-frame-arrow@0.0.3

## 0.0.2

### Patch Changes

- 80123df: Republish with an npm provenance attestation. The previous versions were published from a local machine on 2026-09-23 without provenance (the CI `NPM_TOKEN` secret had expired). No code changes.
- Updated dependencies [80123df]
  - @johnhenry/math-plus-frame-arrow@0.0.2
  - @johnhenry/math-plus-tensor-compile@0.1.1
  - @johnhenry/math-plus-tensor-core@0.1.1

## 0.0.1

### Patch Changes

- 5d7172b: Lower `engines.node` from `>=26.0.0` to `>=24.0.0`. Nothing in these packages needs Node 26: the full test suite passes on Node 24.9, and CI now tests Node 24. Every suite also runs under Bun 1.2.17 (`npm run test:bun`).

  `@johnhenry/math-plus-frame-parquet`: `scanParquet`/`scanParquetLazy` now accept an absolute file path without wildcards under Bun. Bun 1.2's `fs.promises.glob` returns no matches for such a path, so a pattern with no glob metacharacters is now resolved with `stat` on every runtime.

- Updated dependencies [866f3ef]
- Updated dependencies [5d7172b]
- Updated dependencies [e9b691d]
- Updated dependencies [648d5e0]
- Updated dependencies [6beb547]
- Updated dependencies [c00998a]
  - @johnhenry/math-plus-tensor-core@0.1.0
  - @johnhenry/math-plus-tensor-compile@0.1.0
  - @johnhenry/math-plus-frame-arrow@0.0.1

## 0.2.0

### Minor Changes

- 262a154: Add `linalg.powerIteration`: matrix-free dominant (Perron) eigenvalue via a `matvec` closure, so a height-h strip transfer matrix (`|tiles|^h x |tiles|^h` for the generalized Wang tile laboratory, johnhenry/mallory#92) never needs materializing. `eigGeneral` remains the differential-test oracle for small, materialized cases. Fixes #84 (item 4 of 4, closes the issue).

### Patch Changes

- Updated dependencies [262a154]
  - @johnhenry/math-plus-tensor-core@0.2.0
  - @johnhenry/math-plus-tensor-compile@0.0.5

## 0.1.2

### Patch Changes

- 76ad8a7: Widen internal `@johnhenry/math`/`@johnhenry/math-plus-tensor-core`/`@johnhenry/math-plus-tensor-compile` dependency ranges from exact/narrow-caret pins to `>=X <1.0.0`. Under npm's 0.x caret semantics, `^0.8.0` excludes `0.9.0+`, so any consumer already depending on `@johnhenry/math@^0.9.0` (e.g. mallory-graph) got a second, nested, older `@johnhenry/math` copy — silently correct at the JS level, but a `ComplexNumber` returned by `eigGeneral` (typed against the nested class) was rejected by TypeScript as unassignable to the app's own (structurally different) `ComplexNumber` type. Fixes #83.
  - @johnhenry/math-plus-tensor-compile@0.0.4

## 0.1.1

### Patch Changes

- @johnhenry/math-plus-tensor-compile@0.0.3

## 0.1.0

### Minor Changes

- aeeeb35: Gap-analysis backlog (issues #64-#72): additive new API surface across six packages, all backward-compatible.

  - **@johnhenry/math-plus-tensor-core**: eager `Tensor` unary op-table parity with the compiled IR (`exp`/`pow`/`abs`/`neg`/full trig+hyperbolic families/`cbrt`/`log10`/`log2`/`expm1`/`log1p`/`floor`/`ceil`/`round`/`trunc`), plus structural ops `clip`/`prod`/`pad`/`split`/`repeat`/`flip`/`roll`/`nonzero`.
  - **@johnhenry/math-plus-tensor-wasm**: `subInto`/`divInto` WASM kernels, parity with the existing `addInto`/`mulInto`.
  - **@johnhenry/math-plus-adapter-math**: `det`/`inv` (derived from the existing `lu`/`solve`), and `eigGeneral` — eigenvalues of a general non-symmetric real matrix via Hessenberg reduction + shifted QR, returned as `ComplexNumber[]` to support genuine complex-conjugate pairs.
  - **@johnhenry/math-plus-fft**: `fft2`/`ifft2` and `fftshift`/`ifftshift`.
  - **@johnhenry/math-plus-signal**: `correlate`/`correlate1D` (convolution's cross-correlation dual), `freqz` (SOS filter frequency response), `welch` (power spectral density).
  - **@johnhenry/math-plus-tensor-autograd**: `nn.Sequential`, `nn.Dropout`, `nn.huberLoss`, `nn.binaryCrossEntropy`; `optim.Adam`, `optim.RMSprop`, `optim.StepLR` (a learning-rate scheduler — `optim.SGD`/`optim.AdamW`'s `lr` field is now mutable rather than `readonly` to support this, a backward-compatible widening).

### Patch Changes

- Updated dependencies [aeeeb35]
  - @johnhenry/math-plus-tensor-core@0.1.0
  - @johnhenry/math-plus-tensor-compile@0.0.2
