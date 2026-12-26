---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A `Date` in the `filter` of `readParquet` is turned into the unit of the column: `{ t: { $gte: new Date("2024-03-01") } }` works for timestamps in ms, µs and ns and for dates, and so does the plain `{ t: new Date("2024-03-01") }`. It was compared as a number of milliseconds, which gave wrong rows for every unit but ms, and `$eq` and `$in` never matched. A `Date` on any other column, or an invalid one, throws.
