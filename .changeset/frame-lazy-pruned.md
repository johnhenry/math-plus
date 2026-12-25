---
"@johnhenry/math-plus-frame-arrow": patch
---

`collectAsync()` no longer throws "no such column" on a lazy frame when a computed column is dropped by a later `select` and `withColumns` follows, as in `lazy.withColumns({ d: col("c") }).select("b").withColumns({ x: col("b") })`.
