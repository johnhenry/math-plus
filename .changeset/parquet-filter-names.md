---
"@johnhenry/math-plus-frame-parquet": minor
---

`readParquet`, `scanParquet` and `scanParquetLazy` look up every name of a `filter` in the file.

- **Breaking:** a struct field that does not exist throws and lists the ones that do, as a column does. `{ "s.typo": null }` returned every row, and `{ "s.typo": { $eq: 1 } }` none. The same for `a.b` where `a` is not a struct.
- New: a column or field with a dot in its own name can be used. In a file with the columns `k` and `a.b`, a filter on `a.b` said that there is no column `a`. If `a.b` is a column and also the field `b` of a struct `a`, the filter throws.
