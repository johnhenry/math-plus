---
"@johnhenry/math-plus-frame-arrow": patch
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** A struct with two fields of one name throws. A cell is an object, so it kept only the last of the two values, without an error. This goes for structs in a list, struct or map too, and for reading Parquet. A column that is not used is not checked: leave it out with `drop()` before `filter`, `sortBy` or `join`, or with `columns` when reading Parquet, to use the others. `toIPC()` still writes such a column as it is.
