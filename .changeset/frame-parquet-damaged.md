---
"@johnhenry/math-plus-frame-parquet": patch
---

Some damaged Parquet files are refused with a clear error before any rows are read: when a row group names a column that the schema does not have or names one twice, when a column lies outside the file, or when a flat column has another number of values than the row group has rows. Most of these could leave an unhandled rejection, which ends a Node process. This is not a check of the whole file: other damage can still give wrong values, use a lot of memory or fail later, so do not read files from people you do not trust in a process that has to keep running.
