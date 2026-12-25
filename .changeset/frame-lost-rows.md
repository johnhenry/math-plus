---
"@johnhenry/math-plus-frame-arrow": patch
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A frame no longer loses its rows when the only columns used afterwards are constants or counts, as in `frame.rename({ a: "b" }).withColumns({ n: lit(1) }).select("n")`. The result had 0 rows, without an error, after `rename`, `withColumns`, `fillNull` or a `filter` that uses no column, and with `scanParquetLazy`.
