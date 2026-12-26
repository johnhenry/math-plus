---
"@johnhenry/math-plus-frame-parquet": patch
---

`readParquet`: a `filter` with a plain value, `{ id: 5 }`, skips row groups as `{ id: { $eq: 5 } }` does. It returned the right rows, but read every row group. The same for `scanParquet` and `readParquetFile`.
