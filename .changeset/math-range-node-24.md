---
"@johnhenry/math-plus-adapter-math": minor
"@johnhenry/math-plus-mcp": minor
"@johnhenry/math-plus-scalar-types": patch
"@johnhenry/math-plus-signal": patch
---

The range for `@johnhenry/math` is now `^0.5.0 || ^0.6.0` (was `^0.0.1 || ^0.5.0`), so Node 24 gets the same results as Node 26. npm used to install math 0.0.1 on Node 24, because later versions ask for Node 26. With it, `linalg.solve` and `linalg.inv` returned numbers for a singular matrix, `rank` depended on the scale, and the symbolic tools of `math-plus-mcp` read `a sin(x)` as `asin(x)`.

math 0.6 is now accepted. An app that has math 0.6 itself shares its copy with these packages, so `error instanceof SingularMatrixError` works across them.

**On Node 24:** the changes of `math-plus-adapter-math` 0.1.0 now apply there too, so `linalg.solve` and `linalg.inv` throw `SingularMatrixError`. The packages work, but npm prints an `EBADENGINE` warning for `@johnhenry/math`. This includes `math-plus-signal`, which gets math through `math-plus-scalar-types`; its results are the same. If you use npm's `engine-strict`, the install stops: use Node 26, or stay on the previous versions. Yarn 1 refuses the previous versions on Node 24 already.

An existing lockfile keeps the old copy until you update these packages.
