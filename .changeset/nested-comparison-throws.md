---
"@johnhenry/math-plus-frame-arrow": minor
---

**Fixes wrong results.** A comparison on a list, struct or map column in a Frame expression throws. `frame.filter(col("m").eq(lit("a")))` on a map column gave no rows, without an error, whatever the map holds. Filter the rows instead: `frame.toRows().filter((row) => row.m?.some(([key]) => key === "a"))`.

**Breaking:** a comparison with the text that Arrow prints for a cell, such as `col("tags").eq("[1,2]")`, or of such a column with itself, used to match and throws now. `select`, `sortBy`, `join`, `groupBy` and `fn.count(col("m"))` on these columns work as before.

If you also use `math-plus-frame-parquet`, update both together, so that there is one copy of `math-plus-frame-arrow`.
