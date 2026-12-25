---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

Date, nanosecond timestamp and unsigned 64-bit columns are now supported. They used to throw `UnsupportedTypeError` / `UnsupportedParquetTypeError`.

- `date32` (Arrow `date32`, Parquet `DATE`): a cell is the stored day count, a number of days since 1970-01-01. `Series.toDates()` gives `Date`s, `toCSV()` writes `YYYY-MM-DD`, and `fn.month()` accepts it. Expressions and Parquet filters compare day counts.
- `timestamp_ns` (Parquet `TIMESTAMP` with nanosecond unit): a cell is the exact epoch value as a `bigint`, as for the millisecond and microsecond columns.
- `uint64` (Parquet `UINT_64`): a cell is a `bigint`. Arithmetic, sums and casts stay exact and throw on a value outside the range instead of wrapping. `toTensor()` gives a `u64` tensor.

**Breaking for TypeScript users:** the exported `DType` union has three new members, so an exhaustive `switch` over it stops compiling until you add `"date32"`, `"timestamp_ns"` and `"uint64"`. Code that relied on these columns throwing should check `frame.schema` for those dtypes instead; to keep the old refusal, reject them there. Columns that already worked read the same as before, except timestamps inside a list or struct, which are described separately.

**Right and outer joins on keys of different types:** the key column has the left frame's type, and a key that only the right frame has is now converted to it exactly, for example `timestamp_us` 7 to `timestamp_ns` 7000. It used to be copied unconverted, which changed the instant between `timestamp_ms` and `timestamp_us` and could round or wrap a number. A key the left type cannot hold (a `uint64` above the `int64` range, a fraction in an integer column) throws a `RangeError` that names the column and both types; convert the key columns to one type first.

Also fixed: rebuilding a `list` or `struct` that holds a `timestamp_ms` or `timestamp_us` (`filter`, `sortBy`, `join`, `fillNull`) is exact and no longer throws, and `withColumns({ copy: col("ts") })` works on a timestamp column.

`math-plus-frame-parquet` needs this version of `math-plus-frame-arrow`.
