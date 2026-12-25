---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

New column type `decimal128`, for Arrow decimal columns and Parquet DECIMAL columns of up to 38 digits, which used to throw. A cell is the exact decimal text with all of the column's fraction digits, such as `"1.10"`. Sorting, joining, grouping and comparisons go by value and are exact. Arithmetic, `fn.sum`, `fn.mean`, `fn.stddev`, `cast` and `toTensor` throw on such a column.

A Parquet `filter` on a DECIMAL column throws; read the column and use the Frame's `filter` instead, which compares exactly.

**Fixes wrong results:** that includes a DECIMAL column that is not read. Such a filter worked in 0.0.5 but compared rounded numbers, so `{ price: { $eq: -0.0026 } }` could miss a row that holds -0.0026.

**Breaking for files with only the newer DECIMAL annotation:** a DECIMAL stored as INT32 or INT64 with the logical annotation and without the older one was not refused but read as its unscaled integer, `110` for `1.10`. It now reads as `"1.10"`. Files written by pyarrow have both annotations and used to throw.

**Breaking for TypeScript users:** `DType` has a new member `"decimal128"`, so a `switch` that lists every dtype needs a new case. `FieldDescriptor` has `precision` and `scale`.
