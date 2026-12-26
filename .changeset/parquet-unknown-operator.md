---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A condition in the `filter` of `readParquet` that has an unknown operator (`{ value: { $eqq: 1 } }`), no operator (`{ value: {} }`), or that is a `Date` or bytes, throws. It was ignored, and every row came back.
