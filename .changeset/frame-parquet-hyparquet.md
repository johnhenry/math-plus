---
"@johnhenry/math-plus-frame-parquet": patch
---

`frame-parquet` uses `hyparquet` 1.35.3 and `hyparquet-writer` 0.18.12, before 1.28.1 and 0.16.6.

- `readParquet` reads text columns with the encoding DELTA_BYTE_ARRAY in v1 data pages. It threw "unsupported encoding".
- pyarrow and other readers use the minimum and maximum of each row group in files from `writeParquet`, so that a filter there can skip row groups. pyarrow ignored them. Note that a `!=` filter in pyarrow leaves out NaN rows in a row group whose other values are all that value. It does so for its own files too.
- Reading some columns of a remote file takes fewer requests and may fetch a few more bytes: ranges that lie close together are read as one.
