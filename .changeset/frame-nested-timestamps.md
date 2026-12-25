---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

**Breaking:** a `timestamp_ms` or `timestamp_us` inside a `list` or `struct` cell now reads as the exact stored `bigint`, in the column's own unit, like a timestamp column of its own and like `timestamp_ns`. It used to read as epoch milliseconds in a `number`, which rounds large values. To get the old value back, use `Number(v)` for milliseconds and `Number(v) / 1000` for microseconds. In `toCSV()` and `stringifyRows()` such a value is now a string of digits inside the JSON of its cell.

Writing such a column to Parquet works; it threw. `sortBy` on a `timestamp_ms` or `timestamp_us` column orders by the exact value. `Series.unique()` and `valueCounts()` work on lists and structs that hold a `bigint`; with an `int64` inside, they threw.
