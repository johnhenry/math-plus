---
"@johnhenry/math-plus-frame-parquet": minor
---

`readParquet`, `scanParquet` and `scanParquetLazy` look up every name of a `filter` in the file.

- **Breaking:** a struct field that does not exist throws and lists the ones that do, as a column does. `{ "s.typo": null }` returned every row, and `{ "s.typo": { $eq: 1 } }` none. The same for `a.b` where `a` is not a struct.
- **Breaking:** a filter on a map, or on a key of one such as `m.color`, throws when the map is not one of the `columns` too. It already threw when the map is read: hyparquet makes an object of a map, which loses repeated keys and the types of the keys. Read the map and filter the rows instead.
- **Breaking:** some names that worked by accident, as they are properties in JavaScript or an old way to write lists, throw: `li.length` for a list, `s.length` and `s.0` for a text, `a.0` for a list in the old two-level form that is not read.
- New: a column or field with a dot in its own name can be used. In a file with the columns `k` and `a.b`, a filter on `a.b` said that there is no column `a`. If `a.b` is a column and also the field `b` of a struct `a`, the filter throws.
