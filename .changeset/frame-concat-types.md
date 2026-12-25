---
"@johnhenry/math-plus-frame-arrow": patch
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** `concat` throws when the frames do not have the same columns with the same types. Only `.columns` and `.schema` checked the names, and nothing checked the types, so `toRows()`, `toCSV()`, `toIPC()` and `writeParquet` returned wrong data without an error:

- `{ a: 1, b: 2 }` with `{ a: 3, c: 4 }` lost the 4. In 0.0.5 columns were paired by position, so the 4 ended up in column `b`.
- `int32` with `float64`, a number with text, or `timestamp_ms` with `timestamp_us` gave other values than the frames held.

The check covers frames without rows, `collectAsync()`, columns that nothing uses later, types inside lists, structs and maps, time zones and the digits of a decimal. The error names each column with both types and says how to convert it. `scanParquet` and `scanParquetLazy` combine files with `concat`, so files with different columns or types now throw too, as soon as they are scanned. The error names the files and the `columns` that they share, to pass as an option.

The schema of `scanParquetLazy(pattern, { columns })` lists only those columns, and an unknown name in `columns` throws at once. It listed every column of the file.
