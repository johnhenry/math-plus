---
"@johnhenry/math-plus-frame-parquet": minor
---

**Fixes wrong results.** A condition in the `filter` of `readParquet` that hyparquet does not understand throws. That part was ignored, so on its own it let every row through: an unknown operator (`{ value: { $eqq: 1 } }`), no operator (`{ value: {} }`), or bytes.

**Breaking:** some filters that gave the right rows throw now too.

- An unknown key beside a known operator, such as `{ value: { $gte: 1, $comment: "x" } }` or `{ value: { $gte: 1, extra: undefined } }`. Only that key was ignored. Leave it out.
- `{ value: {} }` for "no bounds". Leave the column out of the filter instead.
- An instance of a class that has operators as properties. Pass a plain object: `{ ...bounds }`.
