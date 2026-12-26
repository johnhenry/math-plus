---
"@johnhenry/math-plus-frame-parquet": minor
---

**Fixes wrong results.** A `Date` in the `filter` of `readParquet` is turned into the unit of the column: `{ t: { $gte: new Date("2024-03-01") } }` works for timestamps in ms, µs and ns and for dates, and so does the plain `{ t: new Date("2024-03-01") }`. In an operator it was compared as a number of milliseconds, which gave wrong rows for every unit but ms, and `$eq` and `$in` never matched. The plain form was ignored, and every row came back.

**Breaking:** a `Date` on a column that is not a timestamp or date throws, and so does an invalid one. A `Date` on a number column of epoch milliseconds used to work with `$gt`, `$gte`, `$lt` and `$lte`; pass `date.getTime()`, or `BigInt(date.getTime())` for int64.
