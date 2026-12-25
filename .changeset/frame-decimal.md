---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

New column type `decimal128`, for Arrow decimal columns and Parquet DECIMAL columns of up to 38 digits, which used to throw. A cell is the exact decimal text with all of the column's fraction digits, such as `"1.10"`. Sorting, joining, grouping and comparisons go by value and are exact. Arithmetic, `fn.sum`, `fn.mean`, `fn.stddev`, `cast` and `toTensor` throw on such a column.

A Parquet `filter` on a DECIMAL column that is read throws; use the Frame's `filter` instead. A filter on a DECIMAL column that is not read works as before.

`DType` has a new member `"decimal128"`, so a `switch` that lists every dtype needs a new case. `FieldDescriptor` has `precision` and `scale`.
