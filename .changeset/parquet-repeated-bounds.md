---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A `filter` on a column that is repeated without a `LIST` group could lose rows: `{ r: { $eq: [] } }` skipped row groups that have rows with an empty list. Such a column does not skip row groups any more.

A `LIST` or `MAP` group that is repeated itself throws. Such a `LIST` column was read with wrong rows.
