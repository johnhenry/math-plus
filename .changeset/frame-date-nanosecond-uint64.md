---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

Date, nanosecond timestamp and unsigned 64-bit columns are now supported. They used to throw `UnsupportedTypeError` / `UnsupportedParquetTypeError`.

- `date32` (Arrow `date32`, Parquet `DATE`): a cell is the stored day count, a number of days since 1970-01-01. `Series.toDates()` gives `Date`s, `toCSV()` writes `YYYY-MM-DD`, and `fn.month()` accepts it. Expressions and Parquet filters compare day counts.
- `timestamp_ns` (Parquet `TIMESTAMP` with nanosecond unit): a cell is the exact epoch value as a `bigint`, as for the millisecond and microsecond columns.
- `uint64` (Parquet `UINT_64`): a cell is a `bigint`. Arithmetic, sums and casts stay exact and throw on a value outside the range instead of wrapping. `toTensor()` gives a `u64` tensor.

**Breaking for TypeScript users:** the exported `DType` union has three new members, so an exhaustive `switch` over it stops compiling until you add `"date32"`, `"timestamp_ns"` and `"uint64"`. Code that relied on these columns throwing should check `frame.schema` for those dtypes instead; to keep the old refusal, reject them there. Nothing changes for columns that already worked.

`math-plus-frame-parquet` needs this version of `math-plus-frame-arrow`.
