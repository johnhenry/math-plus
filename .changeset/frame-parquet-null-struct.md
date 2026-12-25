---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results** of `filter` in `readParquet`, `scanParquet` and `scanParquetLazy`.

- The field of a null struct counts as null, as in pyarrow and polars. For `v` = `[null, { x: null }, { x: "a" }]`, `{ "v.x": { $eq: null } }` gives the first two rows, and `{ "v.x": { $ne: null } }` only the third. The first row was on the wrong side. `$in`, `$nin`, `$not` and `$nor` with null follow the same rule.
- A binary column no longer loses rows. Other tools may cut its minimum and maximum inside a character. A `filter` on such a column now reads all row groups.
- Every key of a filter holds. With `$and`, `$or` or `$nor` next to other keys, as in `{ $or: [{ i: 0 }, { i: 2 }], i: { $gte: 1 } }`, a part was left out. Such a filter can now return other rows: fewer in most cases, more inside `$nor`.
