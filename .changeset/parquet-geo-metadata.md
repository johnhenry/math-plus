---
"@johnhenry/math-plus-frame-parquet": patch
---

The `geo` metadata of a GeoParquet file is now read by this package's own code, so a damaged one no longer stops the reading of the other columns. A file whose `geo` entry is not valid JSON, or has one of some wrong shapes, used to throw for every read; now `readParquet(path, { columns: ["id", "name"] })` works. If the entry is not valid JSON, only binary columns without a type of their own are refused, because each of them may be a geometry. Geometry columns are refused as before, with an `UnsupportedParquetTypeError`, and other files read as before.
