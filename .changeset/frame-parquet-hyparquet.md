---
"@johnhenry/math-plus-frame-parquet": patch
---

**Fixes wrong results.**

- A filter on text in a file from `writeParquet` no longer loses rows when the text is longer than 16 bytes and has characters outside ASCII, or when emoji and characters such as `～` are in one row group. This also holds for files from earlier versions: `readParquet` no longer uses the minimum and maximum of their text columns. These can be wrong in the file itself, so write such files again if other tools read them with a filter.
- `$not` on a field of a struct works, as in `{ "v.x": { $not: { $gt: 2 } } }`. It matched every row.

`frame-parquet` uses `hyparquet` 1.35.3 and `hyparquet-writer` 0.18.12, before 1.28.1 and 0.16.6.

- `readParquet` reads text columns with the encoding DELTA_BYTE_ARRAY in v1 data pages. It threw "unsupported encoding".
- Lists of structs in v2 data pages, as pyarrow 21 writes them with `data_page_version="2.0"`, can be read. Most of them threw.
- pyarrow and other readers use the minimum and maximum of each row group in files from `writeParquet`, so that a filter there can skip row groups. pyarrow ignored them. Note that a `!=` filter in pyarrow leaves out NaN rows in a row group whose other values are all that value. It does so for its own files too.
- `created_by` in written files is "math-plus-frame-parquet version" and the version of the package; it was "hyparquet".
- Reading some columns of a remote file takes fewer requests and may fetch a few more bytes: ranges that lie close together are read as one.
