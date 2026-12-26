---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** Text in a Parquet file that starts with a byte order mark (U+FEFF) keeps it while a `filter` runs. The mark was dropped, also from the smallest and largest value of a row group, so `{ s: { $eq: "zebra" } }`, `$in`, `$gte` and other operators could miss rows, and `{ s: "id" }` matched a cell that holds the mark and `id`.
