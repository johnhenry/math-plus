---
"@johnhenry/math-plus-data": minor
---

The range for `@johnhenry/iteration` is now `^0.3.0` (was `^0.0.0 || ^0.3.0`), so Node 24 gets the same results as Node 26. npm used to install iteration 0.0.0 on Node 24, because later versions ask for Node 26. With it, `chunk(n)` and `batch(n)` took an invalid size (`0`, `-1`, `1.5`, `NaN`) and returned everything as one chunk, and `mapConcurrent`, `prefetch` and `abortable` called `return()` on a source that had already thrown.

**On Node 24:** an invalid size now throws a `RangeError` when the dataset is read. The package works, but npm prints an `EBADENGINE` warning for `@johnhenry/iteration`. If you use npm's `engine-strict`, the install stops: use Node 26, or stay on the previous version. Yarn 1 refuses the previous version on Node 24 already.

An existing lockfile keeps the old copy until you update this package. Nothing changes on Node 26.
