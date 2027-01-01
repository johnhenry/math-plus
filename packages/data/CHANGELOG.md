# @johnhenry/math-plus-data

## 0.2.0

### Minor Changes

- 1b29188: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [1b29188]
  - @johnhenry/math-plus-tensor-core@0.3.0

## 0.1.0

### Minor Changes

- 64cb7d9: The range for `@johnhenry/iteration` is now `^0.3.0` (was `^0.0.0 || ^0.3.0`), so Node 24 gets the same results as Node 26. npm used to install iteration 0.0.0 on Node 24, because later versions ask for Node 26. With it, `chunk(n)` and `batch(n)` took an invalid size (`0`, `-1`, `1.5`, `NaN`) and returned everything as one chunk, and `mapConcurrent`, `prefetch` and `abortable` called `return()` on a source that had already thrown.

  **On Node 24:** an invalid size now throws a `RangeError` when the dataset is read. The package works, but npm prints an `EBADENGINE` warning for `@johnhenry/iteration`. If you use npm's `engine-strict`, the install stops: use Node 26, or stay on the previous version. Yarn 1 refuses the previous version on Node 24 already.

  An existing lockfile keeps the old copy until you update this package. Nothing changes on Node 26.

## 0.0.5

### Patch Changes

- 6fc125b: Accept the current releases of the sibling libraries: `@johnhenry/math` is now `^0.0.1 || ^0.4.0` (was `^0.0.1`, which only matched 0.0.1), and in `math-plus-data` `@johnhenry/iteration` is now `^0.0.0 || ^0.3.0`. On Node 26 or later, a fresh install gets math 0.4.0 and iteration 0.3.0, so `instanceof` works across a shared copy and tools such as `symbolic_simplify` include the newer math fixes. Both newer releases declare `engines.node >= 26`; the older alternative is kept for Node 24. An existing lockfile keeps the old copy until you update it.
- Updated dependencies [30a8962]
  - @johnhenry/math-plus-tensor-core@0.2.2

## 0.0.4

### Patch Changes

- d122aef: Published declarations no longer import `./x.ts` (closes #157). tsc's `rewriteRelativeImportExtensions` rewrites `.ts` specifiers to `.js` in emitted JS but not in emitted `.d.ts`, so `dist/*.d.ts` referenced files that aren't in the package, and Deno's type check failed on them. Every package's build now runs `scripts/rewrite-dts-extensions.mjs` after `tsc`:

  - relative `.ts` / `.mts` / `.cts` specifiers in `dist/**/*.d.ts` become `.js` / `.mjs` / `.cjs` (as in laya-js),
  - each `dist/*.js` with a declaration file starts with `// @ts-self-types="./x.d.ts"` (after the `#!` line of a bin), so Deno finds the types when it loads `dist/` as plain files or from a URL instead of through `npm:`. Source maps are shifted by the inserted line.

  No runtime change. The manifest drift test checks every built `dist/` for both.

- Updated dependencies [d122aef]
  - @johnhenry/math-plus-tensor-core@0.2.1

## 0.0.3

### Patch Changes

- Updated dependencies [f68063d]
  - @johnhenry/math-plus-tensor-core@0.2.0

## 0.0.2

### Patch Changes

- 80123df: Republish with an npm provenance attestation. The previous versions were published from a local machine on 2026-09-23 without provenance (the CI `NPM_TOKEN` secret had expired). No code changes.
- Updated dependencies [80123df]
  - @johnhenry/math-plus-tensor-core@0.1.1

## 0.0.1

### Patch Changes

- 5d7172b: Lower `engines.node` from `>=26.0.0` to `>=24.0.0`. Nothing in these packages needs Node 26: the full test suite passes on Node 24.9, and CI now tests Node 24. Every suite also runs under Bun 1.2.17 (`npm run test:bun`).

  `@johnhenry/math-plus-frame-parquet`: `scanParquet`/`scanParquetLazy` now accept an absolute file path without wildcards under Bun. Bun 1.2's `fs.promises.glob` returns no matches for such a path, so a pattern with no glob metacharacters is now resolved with `stat` on every runtime.

- Updated dependencies [866f3ef]
- Updated dependencies [5d7172b]
- Updated dependencies [648d5e0]
- Updated dependencies [6beb547]
- Updated dependencies [c00998a]
  - @johnhenry/math-plus-tensor-core@0.1.0

## 0.0.3

### Patch Changes

- Updated dependencies [262a154]
  - @johnhenry/math-plus-tensor-core@0.2.0

## 0.0.2

### Patch Changes

- Updated dependencies [aeeeb35]
  - @johnhenry/math-plus-tensor-core@0.1.0
