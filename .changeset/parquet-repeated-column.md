---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A Parquet column that is repeated without a `LIST` group around it, as some older tools and protobuf converters write, is read as a list. It was read as a column of single values, and a row with `[2, 3]` gave `0` without an error. A repeated group is read as a list of structs.
