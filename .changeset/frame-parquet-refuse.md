---
"@johnhenry/math-plus-frame-parquet": patch
---

`readParquet` refuses two kinds of column that it read as wrong values: a MAP whose key and value fields have the same name (it gave `[null, null]` pairs), and a DECIMAL that holds a number with more digits than the column declares. The error names the column. To read the rest of such a file, leave the column out with `columns`.
