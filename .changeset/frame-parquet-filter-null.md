---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A `filter` with `$gt`, `$gte`, `$lt` or `$lte` no longer returns rows whose value is null. JavaScript compares null as 0, so `{ a: { $gte: 0 } }` and `{ a: { $lt: 5 } }` returned them. Use `{ $or: [{ a: { $gte: 0 } }, { a: { $eq: null } }] }` to include them. A negated comparison, such as `{ $not: { $gte: 0 } }`, now always includes nulls; before, that depended on the number.
