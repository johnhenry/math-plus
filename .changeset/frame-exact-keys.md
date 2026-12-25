---
"@johnhenry/math-plus-frame-arrow": minor
---

`groupBy` and `join` compare keys by exact value.

- `groupBy` on a `timestamp_ms` or `timestamp_us` column works; it threw a `TypeError`. On a `list` or `struct` column it returned wrong keys (`[0, 0]` for `[1, 2]`), or threw when the column held `int64` values; it now returns the keys themselves.
- **Fixes wrong results.** `groupBy` on a `float32` or `float64` column no longer puts `NaN` and null in one group. Up to 0.0.5 the keys `NaN`, null, `NaN` gave one group with 3 rows; they now give one with 2 and one with 1.
- `join` no longer matches different `int64` keys above 2^53 that round to the same number, and an `int64` key matches a `float64` key only when the values are equal (`1n` and `1.0` still match). Joining on a `list` or `struct` that holds `int64` values works; it threw.
- In a right or outer join on `list` or `struct` keys with different inner types, a key that only the right frame has is converted exactly to the left type, or throws a `RangeError` that names both types. It was copied unconverted, so `[2.5]` could become `[2]` and a microsecond timestamp could be read as milliseconds.

A join that relied on two rounded keys matching now returns fewer rows; convert both key columns to `float64` first to keep the old result.
