#!/usr/bin/env node
/**
 * Generates/refreshes every publishable workspace package's jsr.json from
 * its package.json (issue #25: dual npm+JSR distribution) — a single
 * source of truth instead of two hand-maintained, driftable manifests.
 *
 * This repo's npm packages are scoped `@johnhenry/math-plus-*`, and each
 * package's JSR name is that same scoped npm name (package.json `name` is
 * already JSR-legal, so no extra scoping/prefixing is applied here).
 *
 * JSR publishes/type-checks the TypeScript SOURCE directly (not the
 * compiled `dist/` npm ships), so `exports` points at `./src/index.ts`.
 * Bare-specifier imports of workspace siblings ("@johnhenry/math-plus-tensor-core")
 * and external npm deps ("apache-arrow") need an explicit import map for
 * JSR's resolver — plain npm `dependencies`/`peerDependencies` entries in
 * package.json are translated into `imports` here:
 *   - a `@johnhenry/math-plus-*` workspace sibling (this monorepo's own
 *     family) maps to `jsr:@johnhenry/math-plus-<suffix>@<version>`.
 *   - anything else maps to `npm:<name>@<version>`. That includes
 *     `@johnhenry/math` and `@johnhenry/iteration`: their repository stopped
 *     publishing to JSR (johnhenry/math#177), so new versions are on npm only.
 * Deno/JSR accept ONE comparator per `jsr:`/`npm:` specifier (`^1.2.3`,
 * `~1.2`, `1.2.3`, `1.x`, `*`). npm unions such as the peer range
 * `^0.0.0 || ^0.1.0` are rejected ("Invalid package specifier ...
 * Unexpected character" -- release run 35967422091), as are `>=a <b`
 * ranges, so `jsrRange` keeps the highest alternative of a `||` union and
 * refuses anything else it cannot express.
 *
 * Run manually after adding/bumping a dependency, or wire into a
 * pre-publish CI step (see .github/workflows/release.yml's jsr job).
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const ROOT = new URL("..", import.meta.url).pathname;

const PACKAGE_DIRS = [
  "packages/fft",
  "packages/data",
  "packages/frame-arrow",
  "packages/frame-parquet",
  "packages/image",
  "packages/mcp",
  "packages/safetensors",
  "packages/scalar-types",
  "packages/signal",
  "packages/special",
  "packages/telemetry",
  "packages/tensor-autograd",
  "packages/tensor-compile",
  "packages/tensor-core",
  "packages/tensor-cpu",
  "packages/tensor-mlx",
  "packages/tensor-wasm",
  "packages/tensor-webgpu",
  "adapters/adapter-math",
  "adapters/adapter-onnx",
  "scalars/unit",
];

/**
 * npm workspace packages deliberately NOT published to JSR. Every entry needs
 * a reason; test/manifest-drift.test.ts requires each workspace package to be
 * in exactly one of PACKAGE_DIRS / JSR_EXCLUDED_DIRS.
 */
const JSR_EXCLUDED_DIRS = [
  // packages/web is a build product: its value is the esbuild bundles in dist/bundle/, which JSR (publishing TypeScript source)
  // cannot carry. Its module entries only re-export packages that are on JSR already.
  "packages/web",
  // (the rest) -- packages/tensor-mlx was excluded until @johnhenry/backend-mlx
  // 0.3.0 gained a Deno.dlopen loader (RFC 0001 §12 Q4, #147); it now runs
  // its suites under Deno 2 and publishes to JSR like the rest.
];
for (const dir of JSR_EXCLUDED_DIRS) {
  if (PACKAGE_DIRS.includes(dir)) throw new Error(`${dir} is in both PACKAGE_DIRS and JSR_EXCLUDED_DIRS`);
}

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

// This monorepo's own workspace family — mapped to jsr:@johnhenry/math-plus-<suffix>.
const INTERNAL_SCOPE_PREFIX = "@johnhenry/math-plus-";

/** A version requirement Deno/JSR accept inside a `jsr:`/`npm:` specifier: one ^/~/exact/partial comparator, or `*`. */
export const SPECIFIER_RANGE = /^(?:\*|[\^~]?\d+(?:\.(?:\d+|x|\*)){0,2}(?:-[0-9A-Za-z.-]+)?)$/;

function rangeBase(r) {
  return r
    .replace(/^[\^~]/, "")
    .split("-")[0]
    .split(".")
    .map((p) => (p === "x" || p === "*" ? Number.POSITIVE_INFINITY : Number(p)));
}

/**
 * The package.json range as a Deno/JSR specifier range. A `||` union keeps
 * its highest alternative (`^0.0.0 || ^0.1.0` -> `^0.1.0`): the lower
 * alternatives only exist for npm dedupe across pre-1.0 minors, and JSR
 * resolves the newest match anyway.
 */
export function jsrRange(range) {
  const alts = String(range).split("||").map((r) => r.trim());
  for (const a of alts) {
    if (!SPECIFIER_RANGE.test(a)) throw new Error(`range "${range}": "${a}" is not a single ^/~/exact comparator, which a jsr:/npm: specifier requires`);
  }
  return alts.reduce((best, a) => {
    const x = rangeBase(a);
    const y = rangeBase(best);
    for (let i = 0; i < 3; i++) if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) > (y[i] ?? 0) ? a : best;
    return best;
  });
}

export function buildImports(pkg) {
  const deps = { ...pkg.dependencies, ...pkg.peerDependencies };
  const imports = {};
  for (const [name, version] of Object.entries(deps)) {
    const range = jsrRange(version);
    if (name.startsWith(INTERNAL_SCOPE_PREFIX)) {
      // Workspace sibling, also published to JSR under the same scope
      // (always a caret range there).
      imports[name] = `jsr:${name}@^${range.replace(/^[\^~]/, "")}`;
    } else {
      imports[name] = `npm:${name}@${range}`;
    }
  }
  return imports;
}

/**
 * JSR `exports` from package.json's: a lone "." stays the plain
 * `"./src/index.ts"` string; packages with subpath exports (e.g.
 * `@johnhenry/math-plus-safetensors/tensor`,
 * `@johnhenry/math-plus-tensor-autograd/safetensors`) get an exports MAP,
 * each `./dist/<file>.js` target mapped to its `./src/<file>.ts` source —
 * otherwise those subpaths would silently not exist on JSR.
 */
function buildExports(pkg) {
  const exp = pkg.exports;
  if (!exp || typeof exp !== "object" || Object.keys(exp).length <= 1) return "./src/index.ts";
  const out = {};
  for (const [subpath, target] of Object.entries(exp)) {
    const dist = typeof target === "string" ? target : (target.default ?? target.import);
    const match = /^\.\/dist\/(.+)\.js$/.exec(dist ?? "");
    if (!match) throw new Error(`${pkg.name}: cannot map export "${subpath}" (${JSON.stringify(target)}) to a src/*.ts file`);
    out[subpath] = `./src/${match[1]}.ts`;
  }
  return out;
}

/**
 * What goes to JSR: the source, the documents, and what package.json's `files`
 * has besides `dist/` (such as mcp's `skills/`). frame-parquet and mcp read
 * their version from package.json. Without this list JSR gets the
 * whole folder, tests and fixtures included.
 */
export function buildPublish(pkg) {
  const extra = (pkg.files ?? []).filter((dir) => dir !== "dist");
  return {
    include: ["src/**/*.ts", ...extra.map((dir) => `${dir}/**/*`), "README.md", "CHANGELOG.md", "package.json", "jsr.json"],
    // JSR leaves out what .gitignore names; `!` takes a built folder back in.
    ...(extra.includes("wasm") ? { exclude: ["!wasm"] } : {}),
  };
}

export { PACKAGE_DIRS };

// Importable (test/manifest-drift.test.ts uses jsrRange); writes only when run directly.
if (import.meta.url === `file://${process.argv[1]}`) for (const dir of PACKAGE_DIRS) {
  const pkgPath = join(ROOT, dir, "package.json");
  const pkg = readJson(pkgPath);
  const imports = buildImports(pkg);

  const jsrConfig = {
    name: pkg.name,
    version: pkg.version,
    // JSR hard-requires a license (error[missing-license] otherwise --
    // found on the first real publish run, 2026-08-14).
    license: pkg.license ?? "MIT",
    exports: buildExports(pkg),
    ...(Object.keys(imports).length > 0 ? { imports } : {}),
    publish: buildPublish(pkg),
  };

  const jsrPath = join(ROOT, dir, "jsr.json");
  writeFileSync(jsrPath, `${JSON.stringify(jsrConfig, null, 2)}\n`);
  console.log(`wrote ${dir}/jsr.json (${pkg.name}@${pkg.version})`);
}
