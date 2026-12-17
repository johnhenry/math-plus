# @johnhenry/math-plus-mcp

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
