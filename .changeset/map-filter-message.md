---
"@johnhenry/math-plus-frame-parquet": minor
---

The error for a `filter` of `readParquet` on a map or a decimal says which of the two the column holds, and what to do instead. It used to say "filter the rows" for both. For a decimal column that is the Frame's own `filter`. For a map, or a decimal inside a list, struct or map, it is a filter on the result of `toRows()`; the README has an example.

**Update `math-plus-frame-arrow` and `math-plus-frame-parquet` together.** This version needs the new `math-plus-frame-arrow`. If only one of them is updated, npm installs two copies of `math-plus-frame-arrow`, and `col` and `fn` from your copy fail on a Frame that `readParquet` returns.
