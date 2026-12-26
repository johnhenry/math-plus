---
"@johnhenry/math-plus-frame-parquet": patch
---

The error for a `filter` of `readParquet` on a map or a decimal says which of the two the column holds, and what to do instead. It used to say "filter the rows" for both. For a decimal column that is the Frame's own `filter`. For a map, or a decimal inside a list, struct or map, it is a filter on the result of `toRows()`; the README has an example.
