---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.** Parquet files with LZ4 compression read correctly. Most of them threw "lz4 offset out of range", and some gave other values without an error. ClickHouse wrote LZ4 by default from 23.3 up to 24.3; polars, pyarrow and DuckDB do so on request. The cause was `hyparquet-compressors` 1.1.1; this release uses 1.1.5.
