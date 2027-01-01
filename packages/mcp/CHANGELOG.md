# @johnhenry/math-plus-mcp

## 0.7.0

### Minor Changes

- 1b29188: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [1b29188]
  - @johnhenry/math-plus-tensor-core@0.3.0

## 0.6.0

### Minor Changes

- 7ad8958: The range for `@johnhenry/math` now also accepts 0.7: `^0.5.0 || ^0.6.0 || ^0.7.0`. With math 0.7, some results change.

  **`math-plus-adapter-math`,** and so the `adapterMath` of `math-plus-web`:

  - `linalg.rref` and `linalg.nullSpace` measure "zero" against the largest entry instead of using fixed thresholds. A regular matrix of `1e-20`s now has a null space of zeros only, and vectors that were missing for some matrices of low rank, also ordinary integers, are found.
  - `linalg.rank` gives a matrix and its transpose the same rank, the smaller one where they differed. `[[1, 0], [1, 1e-20]]` has rank 1 (was 2). It is also too high less often for computed matrices, such as a projection `I - QQᵀ`. `linalg.pseudoInverse` and `linalg.conditionNumber` are unchanged and can disagree with it for such a matrix.

  **`math-plus-mcp`:** `symbolic_simplify` repeats its steps until nothing changes, so the text of some results differs: `(x*z)/(x/y)` gives `y*z` (was `z*y`). Expressions nested about 30 levels deep can still change on a second call. The `rank` of `linalg_ops` keeps its own rule.

## 0.5.0

### Minor Changes

- e55c3e7: The range for `@johnhenry/math` is now `^0.5.0 || ^0.6.0` (was `^0.0.1 || ^0.5.0`), so Node 24 gets the same results as Node 26. npm used to install math 0.0.1 on Node 24, because later versions ask for Node 26. With it, `linalg.solve` and `linalg.inv` returned numbers for a singular matrix, `rank` depended on the scale, and the symbolic tools of `math-plus-mcp` read `a sin(x)` as `asin(x)`.

  math 0.6 is now accepted. An app that has math 0.6 itself shares its copy with these packages, so `error instanceof SingularMatrixError` works across them.

  **On Node 24:** the changes of `math-plus-adapter-math` 0.1.0 now apply there too, so `linalg.solve` and `linalg.inv` throw `SingularMatrixError`. The packages work, but npm prints an `EBADENGINE` warning for `@johnhenry/math`. This includes `math-plus-signal`, which gets math through `math-plus-scalar-types`; its results are the same. If you use npm's `engine-strict`, the install stops: use Node 26, or stay on the previous versions. Yarn 1 refuses the previous versions on Node 24 already.

  An existing lockfile keeps the old copy until you update these packages.

- 7ffd036: The package can be bundled for a browser again. Since 0.1.0 a bundler stopped at `node:url`, `node:fs`, `node:fs/promises` and `node:path`. There is now an entry for the `browser` condition with the same names and the same tools. It has no skills, which are files: `createServer()` gives the tools only, and `loadSkills()` rejects. The tools run on the calling thread there, without a time or memory limit.

  Nothing changes on Node, Bun and Deno. If you bundle for another runtime with the `browser` condition, you get the new entry as well, so a server that needs the skills has to be bundled without that condition.

## 0.4.1

### Patch Changes

- 63f3823: The range for `@johnhenry/math` is now `^0.0.1 || ^0.5.0` (was `^0.0.1 || ^0.4.0`). As before, npm installs 0.0.1 on Node 24.

  **Breaking in `math-plus-adapter-math`,** and so in the `adapterMath` of `math-plus-web`, with math 0.5.0:

  - `linalg.solve` and `linalg.inv` throw `SingularMatrixError` for a singular matrix. `solve` used to return 0 for a component that is not determined, which is not a solution in general. `linalg.leastSquares(a, b)` still gives that answer.
  - `linalg.solve`, `rank`, `pseudoInverse` and `conditionNumber` no longer depend on the scale of the matrix. A regular matrix of `1e-20`s had rank 0 and got zeros; it is now solved.
  - `rank` of a nearly singular matrix can be higher, and its `pseudoInverse` can then have very large entries. For `[[1, 1], [1, 1 + 1e-13]]` the rank is 2 (was 1), and the entries are about `1e13` (were about `0.25`). `conditionNumber` goes up to about `1e15` for such a matrix.
  - Singular vectors and eigenvectors can have the opposite sign.

  The `rank` of `linalg_ops` in `math-plus-mcp` keeps its rule, a threshold of `1e-9`. Its symbolic tools get the fixes of math 0.5.0; `a sin(x)`, which was read as `asin(x)`, is now an error.

## 0.4.0

### Minor Changes

- 0c88b7f: `symbolic_simplify`, `symbolic_differentiate`, `symbolic_integrate` and `symbolic_solve` now run in the same worker thread as the tools added in 0.3.0, so one very expensive expression (for example a tall power tower `x^x^x^...`) can no longer block the server.

  **Changed behaviour:** a call to one of these four tools that needs more than 5 seconds or 256 MB now returns an `isError` result instead of running until it finishes, and under heavy load it can return the "server is busy" error. Each call also pays for a worker start. Inputs that finish within the limits give the same results and messages as before. There is no switch for the old behaviour; for an unlimited computation, call `Symbolic` from `@johnhenry/math` directly. Where no worker thread is available (a browser bundle) these tools still run inline, without a limit.

### Patch Changes

- 6fc125b: Accept the current releases of the sibling libraries: `@johnhenry/math` is now `^0.0.1 || ^0.4.0` (was `^0.0.1`, which only matched 0.0.1), and in `math-plus-data` `@johnhenry/iteration` is now `^0.0.0 || ^0.3.0`. On Node 26 or later, a fresh install gets math 0.4.0 and iteration 0.3.0, so `instanceof` works across a shared copy and tools such as `symbolic_simplify` include the newer math fixes. Both newer releases declare `engines.node >= 26`; the older alternative is kept for Node 24. An existing lockfile keeps the old copy until you update it.
- d319290: **Fixes wrong results.** A column called `__proto__` is kept like any other. `Frame.fromCSV`, `readParquet`, `scanParquet`, `rename`, `withColumns`, `groupBy`, `join` and every step that builds the rows again lost it, and often the other columns too, without an error. The same goes for a struct field with that name.

  **The order of columns changes** when some have names such as `1` and `2`: they now keep their place. Until now a step such as `rename` or `filter`, and reading CSV or Parquet, put them first in `toArrow()`, `toCSV()` and `toIPC()`. Check code that takes such columns by position. The keys of a row object still come in JavaScript's order.

  Also fixed:

  - `writeParquet` of a frame with a column called `constructor` or `toString` next to a list, struct or map.
  - A struct cell without one of its fields, as in `fillNull({ s: { a: "x" } })`, has null there. A number was 0, and a field called `constructor` got the function that every object inherits.
  - tensor-autograd: `io.loadCheckpoint` refused a tensor called `constructor` or `toString` as a duplicate, and it and the safetensors functions lost one called `__proto__`.
  - mcp: `tensor_pipeline` skipped the operation `constructor` instead of refusing it.
  - `readParquet` with a `filter` on a column that the file does not have says which columns there are, as it does for `columns`.

  In code that names the column, write `{ ["__proto__"]: ... }`: without the brackets JavaScript sets the prototype of the object.

- 6fc125b: `symbolic_taylor` keeps its `(x - center)^n` form with `@johnhenry/math` 0.4.0, whose `simplify` would otherwise expand it back into a plain polynomial.
- Updated dependencies [30a8962]
  - @johnhenry/math-plus-tensor-core@0.2.2

## 0.3.0

### Minor Changes

- 5bedc15: Seven new tools, a safer `linalg_solve`, and MCP annotations and structured output on every tool.

  **Behaviour change: `linalg_solve` now validates its input.** It used to return meaningless vectors (or `null` entries) for a non-square `a`, a `b` of the wrong length, and singular matrices. It now returns an `isError` result for each: `a` must be non-empty, rectangular and square; `b` must have one entry per row; and `a` is refused as singular or too ill-conditioned when, after scaling by an exact power of two so its largest entry is about 1, the smallest LU pivot is at or below `1e-10` (condition numbers above roughly `1e10`) or the backward error `‖Ax−b‖∞ / (‖A‖∞‖x‖∞ + ‖b‖∞)` exceeds `1e-8`. A matrix that is merely tiny or huge is judged by that relative rule, not an absolute one. Successful results gain a `residualNorm` field (the 2-norm of `Ax−b`); `x` is unchanged for well-posed systems, except that it is now computed in 64-bit floats: the old path went through f32 tensors and rounded every entry to about 7 digits (`[[3]]·x = [1]` gave `0.3333333432674408`, now `0.3333333333333333`). The `ragged rows`, `non-empty` and `element cap` error messages are unchanged.

  **New tools** (so `registerMathTools(server)` and `buildServer()` now register sixteen tools): `symbolic_limit`, `symbolic_taylor`, `symbolic_expand`, `symbolic_factor`, `symbolic_substitute`, `symbolic_solve_system`, `linalg_ops` (`det`, `rank`, `inv`, `matmul`). Hosts that pin the tool list (for example a fixture of names and schemas) will see them appear. `symbolic_taylor` runs its own derivative loop with a per-order size check instead of calling `Symbolic.taylor`: the engine's version has no size check (it exhausts memory around order 7 to 10 for rational or nested expressions) and returns `NaN` coefficients for `atan(x)`, `1/(1+x^2)` and `sin(x)^2*cos(x)`; this one is equal to it wherever it is sound and correct where it is not.

  **Hostile-input guards on the new tools.** Expression length, parsed size, nesting depth, `sum`/`product` iteration ranges, estimated expansion size, estimated substitution size, Taylor derivative size and matrix dimension are checked before any work, and a worker thread with a 5 s / 256 MB limit backs them up on hosts that have one. At most four workers run at once (further calls queue); a worker that cannot start (for example a bundler that dropped `worker.js`) makes that call run inline under the static guards only. `symbolic_limit` no longer returns an engine value that the expression's own values contradict or an oscillating expression's lucky sample (`cos(1/x)` from the right used to answer `0.937`; `(exp(x^2)-1-x^2-x^4/2)/x^6` used to answer `8.9e19`, the true limit being `1/6`): both are errors. `symbolic_taylor` errors at a center where a derivative jumps (`abs(x)` about 0 used to give the polynomial `0`).

  **Three loops bounded in the original tools** (results and messages for every input that finished before are unchanged): `symbolic_evaluate` refuses a `sum`/`product` that would run more than 5,000,000 iterations, definite `symbolic_integrate` more than 20,000, and `linalg_solve` a system over 500 x 500 (a 1000 x 1000 system blocked the server for about 14 s). The other original tools are otherwise unchanged and still have no size checks.

  **Every tool** now carries MCP annotations (`readOnlyHint: true`, `idempotentHint: true`, `destructiveHint: false`, `openWorldHint: false`), returns `structuredContent` next to the unchanged text content, and declares an `outputSchema` where the shape is fixed (all but `symbolic_integrate` and `linalg_ops`). Non-finite numbers stay `null` in both, as before. The server now reports the version from `package.json` instead of `0.0.0`.

  **Dependencies:** `@johnhenry/math-plus-adapter-math` is no longer a dependency (the tools call `MatrixMath` from `@johnhenry/math` directly, in f64); the `@modelcontextprotocol/server` and `zod` peer dependencies are as in 0.2.0. The three bundled skills describe the new tools and drop the "validate before you solve" caveat that no longer applies.

## 0.2.0

### Minor Changes

- 4edcadb: Add `registerMathTools(server: McpServer): void`, a supported export that registers exactly the nine math tools on a caller-supplied `@modelcontextprotocol/server` `McpServer`. It creates no server, attaches no skills and leaves the server's name and capabilities alone. Tool names, descriptions, schemas, results and errors are identical to what `buildServer()` serves (`buildServer()` is now `new McpServer({...})` plus `registerMathTools(server)`, behaviour unchanged). Calling it twice on one server throws the SDK's duplicate-tool error.

  Consumer-visible change: `@modelcontextprotocol/server` (`^2.5.0`) and `zod` (`^4.2.0`) move from `dependencies` to `peerDependencies`, so an app that passes its own `McpServer` shares a single copy. npm 7+, pnpm 8+ (default `auto-install-peers`) and Bun install peers automatically (including for `npx math-plus-mcp`); Yarn, older pnpm and `legacy-peer-deps` setups must now list both packages in their own dependencies, or the import will fail to resolve.

## 0.1.0

### Minor Changes

- 895e598: Migrate to `@modelcontextprotocol/server` 2.x (zod 4) and serve skills through the MCP Skills extension (SEP-2640).

  - Tool names, descriptions, argument shapes and results are unchanged; a baseline fixture captured from the 1.x server is tested against both 2025-era and 2026-07-28 clients. Tool input JSON Schemas now come from zod 4, so they gain harmless extras (`propertyNames` on `variables`, safe-integer `minimum`/`maximum` on integer fields). Wording of protocol-level argument-validation errors now comes from the new SDK.
  - New skills bundled in the package (`skills/`): `math-plus-mcp`, `math-plus-symbolic`, `math-plus-numeric`. The CLI (`math-plus-mcp`) serves them to clients that support the extension.
  - New exports `createServer()` (async; tools plus skills, tools only when the module is not loaded from a `file:` URL, e.g. over https from JSR), `loadSkills()` (async) and `skillsDir` (`undefined` off `file:`). The skills code is imported lazily, so `buildServer()` stays free of `node:fs`. `buildServer()` is unchanged: synchronous, tools only, no skills.
  - Breaking for programmatic consumers who pass their own transport or SDK objects: the returned `McpServer` is now the 2.x class, so connect it with 2.x transports (`@modelcontextprotocol/server/stdio`, `InMemoryTransport` from `@modelcontextprotocol/server`) and use `@modelcontextprotocol/client` for clients. The `@modelcontextprotocol/sdk` 1.x dependency is removed.

## 0.0.5

### Patch Changes

- d122aef: Published declarations no longer import `./x.ts` (closes #157). tsc's `rewriteRelativeImportExtensions` rewrites `.ts` specifiers to `.js` in emitted JS but not in emitted `.d.ts`, so `dist/*.d.ts` referenced files that aren't in the package, and Deno's type check failed on them. Every package's build now runs `scripts/rewrite-dts-extensions.mjs` after `tsc`:

  - relative `.ts` / `.mts` / `.cts` specifiers in `dist/**/*.d.ts` become `.js` / `.mjs` / `.cjs` (as in laya-js),
  - each `dist/*.js` with a declaration file starts with `// @ts-self-types="./x.d.ts"` (after the `#!` line of a bin), so Deno finds the types when it loads `dist/` as plain files or from a URL instead of through `npm:`. Source maps are shifted by the inserted line.

  No runtime change. The manifest drift test checks every built `dist/` for both.

- Updated dependencies [d122aef]
  - @johnhenry/math-plus-tensor-core@0.2.1
  - @johnhenry/math-plus-adapter-math@0.0.5

## 0.0.4

### Patch Changes

- Updated dependencies [f68063d]
  - @johnhenry/math-plus-tensor-core@0.2.0
  - @johnhenry/math-plus-adapter-math@0.0.4

## 0.0.3

### Patch Changes

- Updated dependencies [739e3be]
  - @johnhenry/math-plus-tensor-core@0.1.2
  - @johnhenry/math-plus-adapter-math@0.0.3

## 0.0.2

### Patch Changes

- 80123df: Republish with an npm provenance attestation. The previous versions were published from a local machine on 2026-09-23 without provenance (the CI `NPM_TOKEN` secret had expired). No code changes.
- Updated dependencies [80123df]
  - @johnhenry/math-plus-tensor-core@0.1.1
  - @johnhenry/math-plus-adapter-math@0.0.2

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
  - @johnhenry/math-plus-adapter-math@0.0.1

## 0.0.5

### Patch Changes

- Updated dependencies [262a154]
- Updated dependencies [262a154]
  - @johnhenry/math-plus-adapter-math@0.2.0
  - @johnhenry/math-plus-tensor-core@0.2.0

## 0.0.4

### Patch Changes

- Updated dependencies [76ad8a7]
  - @johnhenry/math-plus-adapter-math@0.1.2

## 0.0.3

### Patch Changes

- @johnhenry/math-plus-adapter-math@0.1.1

## 0.0.2

### Patch Changes

- Updated dependencies [aeeeb35]
  - @johnhenry/math-plus-tensor-core@0.1.0
  - @johnhenry/math-plus-adapter-math@0.1.0
