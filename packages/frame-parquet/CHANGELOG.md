# @johnhenry/math-plus-frame-parquet

## 0.5.0

### Minor Changes

- 1b29188: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [1b29188]
  - @johnhenry/math-plus-frame-arrow@0.3.0

## 0.4.0

### Minor Changes

- 97b5f34: The error for a `filter` of `readParquet` on a map or a decimal says which of the two the column holds, and what to do instead. It used to say "filter the rows" for both. For a decimal column that is the Frame's own `filter`. For a map, or a decimal inside a list, struct or map, it is a filter on the result of `toRows()`; the README has an example.

  **Update `math-plus-frame-arrow` and `math-plus-frame-parquet` together.** This version needs the new `math-plus-frame-arrow`. If only one of them is updated, npm installs two copies of `math-plus-frame-arrow`, and `col` and `fn` from your copy fail on a Frame that `readParquet` returns.

### Patch Changes

- Updated dependencies [97b5f34]
  - @johnhenry/math-plus-frame-arrow@0.2.0

## 0.3.1

### Patch Changes

- 41ba8c7: The `geo` metadata of a GeoParquet file is now read by this package's own code, so a damaged one no longer stops the reading of the other columns. A file whose `geo` entry is not valid JSON, or has one of some wrong shapes, used to throw for every read; now `readParquet(path, { columns: ["id", "name"] })` works. If the entry is not valid JSON, only binary columns without a type of their own are refused, because each of them may be a geometry. Geometry columns are refused as before, with an `UnsupportedParquetTypeError`, and other files read as before.
- Updated dependencies [7adcc53]
  - @johnhenry/math-plus-frame-arrow@0.1.3

## 0.3.0

### Minor Changes

- 1f30478: **Fixes wrong results.** A `Date` in the `filter` of `readParquet` is turned into the unit of the column: `{ t: { $gte: new Date("2024-03-01") } }` works for timestamps in ms, µs and ns and for dates, and so does the plain `{ t: new Date("2024-03-01") }`. In an operator it was compared as a number of milliseconds, which gave wrong rows for every unit but ms, and `$eq` and `$in` never matched. The plain form was ignored, and every row came back.

  **Breaking:** a `Date` on a column that is not a timestamp or date throws, and so does an invalid one. A `Date` on a number column of epoch milliseconds used to work with `$gt`, `$gte`, `$lt` and `$lte`; pass `date.getTime()`, or `BigInt(date.getTime())` for int64.

- d8e1445: **Fixes wrong results.** A condition in the `filter` of `readParquet` that hyparquet does not understand throws. That part was ignored, so on its own it let every row through: an unknown operator (`{ value: { $eqq: 1 } }`), no operator (`{ value: {} }`), or bytes.

  **Breaking:** some filters that gave the right rows throw now too.

  - An unknown key beside a known operator, such as `{ value: { $gte: 1, $comment: "x" } }` or `{ value: { $gte: 1, extra: undefined } }`. Only that key was ignored. Leave it out.
  - `{ value: {} }` for "no bounds". Leave the column out of the filter instead.
  - An instance of a class that has operators as properties. Pass a plain object: `{ ...bounds }`.

### Patch Changes

- ed1a38a: **Fixes wrong results.** A `filter` on a column that is repeated without a `LIST` group could lose rows: `{ r: { $eq: [] } }` skipped row groups that have rows with an empty list. Such a column does not skip row groups any more.

  A `LIST` or `MAP` group that is repeated itself throws. Such a `LIST` column was read with wrong rows.

- Updated dependencies [a81f07a]
- Updated dependencies [269f897]
  - @johnhenry/math-plus-frame-arrow@0.1.2

## 0.2.0

### Minor Changes

- 33ba755: `readParquet`, `scanParquet` and `scanParquetLazy` look up every name of a `filter` in the file.

  - **Breaking:** a struct field that does not exist throws and lists the ones that do, as a column does. `{ "s.typo": null }` returned every row, and `{ "s.typo": { $eq: 1 } }` none. The same for `a.b` where `a` is not a struct.
  - **Breaking:** a filter on a map, or on a key of one such as `m.color`, throws when the map is not one of the `columns` too. It already threw when the map is read: hyparquet makes an object of a map, which loses repeated keys and the types of the keys. Read the map and filter the rows instead.
  - **Breaking:** some names that worked by accident, as they are properties in JavaScript or an old way to write lists, throw: `li.length` for a list, `s.length` and `s.0` for a text, `a.0` for a list in the old two-level form that is not read.
  - New: a column or field with a dot in its own name can be used. In a file with the columns `k` and `a.b`, a filter on `a.b` said that there is no column `a`. If `a.b` is a column and also the field `b` of a struct `a`, the filter throws.

### Patch Changes

- 920f80c: **Fixes wrong results.** Text in a Parquet file that starts with a byte order mark (U+FEFF) keeps it while a `filter` runs. The mark was dropped, also from the smallest and largest value of a row group, so `{ s: { $eq: "zebra" } }`, `$in`, `$gte` and other operators could miss rows, and `{ s: "id" }` matched a cell that holds the mark and `id`.
- 193b9a8: `readParquet`: a `filter` with a plain value, `{ id: 5 }`, skips row groups as `{ id: { $eq: 5 } }` does. It returned the right rows, but read every row group. The same for `scanParquet` and `readParquetFile`.
- a05328b: **Fixes wrong results.** A Parquet column that is repeated without a `LIST` group around it, as some older tools and protobuf converters write, is read as a list. It was read as a column of single values, and a row with `[2, 3]` gave `0` without an error. A repeated group is read as a list of structs.
- Updated dependencies [4773c10]
- Updated dependencies [5cd5d91]
  - @johnhenry/math-plus-frame-arrow@0.1.1

## 0.1.0

### Minor Changes

- df724a7: **Fixes wrong results.** A column is no longer lost because another one has the same name. These now throw; they kept one of the two columns, without an error:

  - two joins in a row that both add `id_right`, or any `join` whose suffixed name is taken. Pass another suffix, as in `join(other, { on: "k", suffix: "_right2" })`, or rename the column first.
  - `rename` to the name of another column. Swapping two names in one call still works.
  - `groupBy("k").aggregate({ k: ... })`, where the aggregate replaced the key.
  - `Frame.fromArrow`, `fromIPC` and `fromLazySource` with a name that occurs twice, `fromCSV` with a repeated or a second empty name in the header (see below), and `readParquet` for such a file. With `columns`, a Parquet file can still be read without those columns.

  New: `Frame.fromCSV(text, { header: ["a", "b", "x", "y"] })` uses these names in place of the header row, for files whose header repeats a name or ends in commas; add `.drop("x", "y")` for columns you do not need. The error prints this call with names filled in. For a file without a header row, pass `hasHeader: false` too: then the first row is data.

  **Breaking:** `select`, `drop` and `rename` throw for a column that does not exist, and list the columns that do. They ignored it, so a typing error went unnoticed, and `rename({ missing: "b" }).select("b")` gave rows without `b`. If a column may be missing, filter the names first: `frame.drop(...names.filter((name) => frame.columns.includes(name)))`. `sortBy`, `dropNull`, `groupBy` and `join` already threw when the rows were used; they now do so for `.columns` and `.schema` too, and `collectAsync()` throws before it reads anything.

  Also fixed: `rename({ ... })` and `fillNull({ ... })` on a frame with a column called `toString` or `constructor`; and `select("a", "a")` and `groupBy("k", "k")` give the column once in `toArrow()`, `toCSV()` and `toIPC()` too.

- e6fdae5: Date, nanosecond timestamp and unsigned 64-bit columns are now supported. They used to throw `UnsupportedTypeError` / `UnsupportedParquetTypeError`.

  - `date32` (Arrow `date32`, Parquet `DATE`): a cell is the stored day count, a number of days since 1970-01-01. `Series.toDates()` gives `Date`s, `toCSV()` writes `YYYY-MM-DD`, and `fn.month()` accepts it. Expressions and Parquet filters compare day counts.
  - `timestamp_ns` (Parquet `TIMESTAMP` with nanosecond unit): a cell is the exact epoch value as a `bigint`, as for the millisecond and microsecond columns.
  - `uint64` (Parquet `UINT_64`): a cell is a `bigint`. Arithmetic, sums and casts stay exact and throw on a value outside the range instead of wrapping. `toTensor()` gives a `u64` tensor.

  **Breaking for TypeScript users:** the exported `DType` union has three new members, so an exhaustive `switch` over it stops compiling until you add `"date32"`, `"timestamp_ns"` and `"uint64"`. Code that relied on these columns throwing should check `frame.schema` for those dtypes instead; to keep the old refusal, reject them there. Columns that already worked read the same as before, except timestamps inside a list or struct, which are described separately.

  **Right and outer joins on keys of different types:** the key column has the left frame's type, and a key that only the right frame has is now converted to it exactly, for example `timestamp_us` 7 to `timestamp_ns` 7000. It used to be copied unconverted, which changed the instant between `timestamp_ms` and `timestamp_us` and could round or wrap a number. A key the left type cannot hold (a `uint64` above the `int64` range, a fraction in an integer column) throws a `RangeError` that names the column and both types; convert the key columns to one type first.

  Also fixed: rebuilding a `list` or `struct` that holds a `timestamp_ms` or `timestamp_us` (`filter`, `sortBy`, `join`, `fillNull`) is exact and no longer throws, and `withColumns({ copy: col("ts") })` works on a timestamp column.

  `math-plus-frame-parquet` needs this version of `math-plus-frame-arrow`.

- ea1edfb: New column type `decimal128`, for Arrow decimal columns and Parquet DECIMAL columns of up to 38 digits, which used to throw. A cell is the exact decimal text with all of the column's fraction digits, such as `"1.10"`. Sorting, joining, grouping and comparisons go by value and are exact. Arithmetic, `fn.sum`, `fn.mean`, `fn.stddev`, `cast` and `toTensor` throw on such a column.

  A Parquet `filter` on a DECIMAL column throws; read the column and use the Frame's `filter` instead, which compares exactly.

  **Fixes wrong results:** that includes a DECIMAL column that is not read. Such a filter worked in 0.0.5 but compared rounded numbers, so `{ price: { $eq: -0.0026 } }` could miss a row that holds -0.0026.

  **Breaking for files with only the newer DECIMAL annotation:** a DECIMAL stored as INT32 or INT64 with the logical annotation and without the older one was not refused but read as its unscaled integer, `110` for `1.10`. It now reads as `"1.10"`. Files written by pyarrow have both annotations and used to throw.

  **Breaking for TypeScript users:** `DType` has a new member `"decimal128"`, so a `switch` that lists every dtype needs a new case. `FieldDescriptor` has `precision` and `scale`.

- 024254d: New column type `map`, for Arrow map columns and Parquet MAP columns, which used to throw. A cell is an array of `[key, value]` pairs in stored order, so keys keep their type and repeated keys are kept; `new Map(cell)` gives a lookup. Maps are read, written, filtered along, sorted along, joined, grouped by and concatenated like the other nested types, with a value up to one nesting level of its own (`map<utf8, list<int64>>`).

  **Breaking for TypeScript users:** `DType` has a new member `"map"`, so a `switch` that lists every dtype needs a new case. `FieldDescriptor` has `mapKey` and `mapValue`.

- 573175b: **Breaking:** a `timestamp_ms` or `timestamp_us` inside a `list` or `struct` cell now reads as the exact stored `bigint`, in the column's own unit, like a timestamp column of its own and like `timestamp_ns`. It used to read as epoch milliseconds in a `number`, which rounds large values. To get the old value back, use `Number(v)` for milliseconds and `Number(v) / 1000` for microseconds. In `toCSV()` and `stringifyRows()` such a value is now a string of digits inside the JSON of its cell.

  Writing such a column to Parquet works; it threw. `sortBy` on a `timestamp_ms` or `timestamp_us` column orders by the exact value. `Series.unique()` and `valueCounts()` work on lists and structs that hold a `bigint`; with an `int64` inside, they threw.

- a514926: Columns may now have two nesting levels: `list<struct>`, `list<list>`, `struct<list>` and `struct<struct>`. They read as plain arrays and objects at every level, work in `filter`, `sortBy`, `join`, `groupBy`, `concat` and Arrow IPC, and are read from and written to Parquet. They used to throw `UnsupportedTypeError` or `UnsupportedParquetTypeError`; a third level still does.

  A `FieldDescriptor` for a list has a new field `item`, the full description of the item type. `itemDType` stays.

  **Breaking:** `itemDType` can now be `"list"` or `"struct"`, so code that lists its values needs new cases.

  **Breaking:** a Parquet STRUCT with a repeated field that is not in a LIST group now throws `UnsupportedParquetTypeError`; it was typed as if it were not repeated. To read the rest of such a file, leave the column out with `columns`.

### Patch Changes

- d319290: **Fixes wrong results.** A column called `__proto__` is kept like any other. `Frame.fromCSV`, `readParquet`, `scanParquet`, `rename`, `withColumns`, `groupBy`, `join` and every step that builds the rows again lost it, and often the other columns too, without an error. The same goes for a struct field with that name.

  **The order of columns changes** when some have names such as `1` and `2`: they now keep their place. Until now a step such as `rename` or `filter`, and reading CSV or Parquet, put them first in `toArrow()`, `toCSV()` and `toIPC()`. Check code that takes such columns by position. The keys of a row object still come in JavaScript's order.

  Also fixed:

  - `writeParquet` of a frame with a column called `constructor` or `toString` next to a list, struct or map.
  - A struct cell without one of its fields, as in `fillNull({ s: { a: "x" } })`, has null there. A number was 0, and a field called `constructor` got the function that every object inherits.
  - tensor-autograd: `io.loadCheckpoint` refused a tensor called `constructor` or `toString` as a duplicate, and it and the safetensors functions lost one called `__proto__`.
  - mcp: `tensor_pipeline` skipped the operation `constructor` instead of refusing it.
  - `readParquet` with a `filter` on a column that the file does not have says which columns there are, as it does for `columns`.

  In code that names the column, write `{ ["__proto__"]: ... }`: without the brackets JavaScript sets the prototype of the object.

- c54b4a2: **Fixes wrong results.** `concat` throws when the frames do not have the same columns with the same types. Only `.columns` and `.schema` checked the names, and nothing checked the types, so `toRows()`, `toCSV()`, `toIPC()` and `writeParquet` returned wrong data without an error:

  - `{ a: 1, b: 2 }` with `{ a: 3, c: 4 }` lost the 4. In 0.0.5 columns were paired by position, so the 4 ended up in column `b`.
  - `int32` with `float64`, a number with text, or `timestamp_ms` with `timestamp_us` gave other values than the frames held.

  The check covers frames without rows, `collectAsync()`, columns that nothing uses later, types inside lists, structs and maps, time zones and the digits of a decimal. The error names each column with both types and says how to convert it. `scanParquet` and `scanParquetLazy` combine files with `concat`, so files with different columns or types now throw too, as soon as they are scanned. The error names the files and the `columns` that they share, to pass as an option.

  The schema of `scanParquetLazy(pattern, { columns })` lists only those columns, and an unknown name in `columns` throws at once. It listed every column of the file.

- c42cd2e: **Fixes wrong results.** A frame no longer loses its rows when the only columns used afterwards are constants or counts, as in `frame.rename({ a: "b" }).withColumns({ n: lit(1) }).select("n")`. The result had 0 rows, without an error, after `rename`, `withColumns`, `fillNull` or a `filter` that uses no column, and with `scanParquetLazy`.
- cf07f70: Some damaged Parquet files are refused with a clear error before any rows are read: when a row group names a column that the schema does not have or names one twice, when a column lies outside the file, or when a flat column has another number of values than the row group has rows. Most of these could leave an unhandled rejection, which ends a Node process. This is not a check of the whole file: other damage can still give wrong values, use a lot of memory or fail later, so do not read files from people you do not trust in a process that has to keep running.
- bf17744: **Fixes wrong results.** A `filter` with `$gt`, `$gte`, `$lt` or `$lte` no longer returns rows whose value is null. JavaScript compares null as 0, so `{ a: { $gte: 0 } }` and `{ a: { $lt: 5 } }` returned them. Use `{ $or: [{ a: { $gte: 0 } }, { a: { $eq: null } }] }` to include them. A negated comparison, such as `{ $not: { $gte: 0 } }`, now always includes nulls; before, that depended on the number.
- 12b80d0: **Fixes wrong results.**

  - A filter on text in a file from `writeParquet` no longer loses rows when the text is longer than 16 bytes and has characters outside ASCII, or when emoji and characters such as `～` are in one row group. This also holds for files from earlier versions: `readParquet` no longer uses the minimum and maximum of their text columns. These can be wrong in the file itself, so write such files again if other tools read them with a filter.
  - `$not` on a field of a struct works, as in `{ "v.x": { $not: { $gt: 2 } } }`. It matched every row.

  `frame-parquet` uses `hyparquet` 1.35.3 and `hyparquet-writer` 0.18.12, before 1.28.1 and 0.16.6.

  - `readParquet` reads text columns with the encoding DELTA_BYTE_ARRAY in v1 data pages. It threw "unsupported encoding".
  - pyarrow and other readers use the minimum and maximum of each row group in files from `writeParquet`, so that a filter there can skip row groups. pyarrow ignored them. Note that a `!=` filter in pyarrow leaves out NaN rows in a row group whose other values are all that value. It does so for its own files too.
  - `created_by` in written files is "math-plus-frame-parquet version" and the version of the package; it was "hyparquet".
  - Reading some columns of a remote file takes fewer requests and may fetch a few more bytes: ranges that lie close together are read as one.

- 4bbeba9: **Fixes wrong results.** Parquet files with LZ4 compression read correctly. Most of them threw "lz4 offset out of range", and some gave other values without an error. ClickHouse wrote LZ4 by default from 23.3 up to 24.3; polars, pyarrow and DuckDB do so on request. The cause was `hyparquet-compressors` 1.1.1; this release uses 1.1.5.
- 086e230: **Fixes wrong results** of `filter` in `readParquet`, `scanParquet` and `scanParquetLazy`.

  - The field of a null struct counts as null, as in pyarrow and polars. For `v` = `[null, { x: null }, { x: "a" }]`, `{ "v.x": { $eq: null } }` gives the first two rows, and `{ "v.x": { $ne: null } }` only the third. The first row was on the wrong side. `$in`, `$nin`, `$not` and `$nor` with null follow the same rule.
  - A binary column no longer loses rows. Other tools may cut its minimum and maximum inside a character. A `filter` on such a column now reads all row groups.
  - Every key of a filter holds. With `$and`, `$or` or `$nor` next to other keys, as in `{ $or: [{ i: 0 }, { i: 2 }], i: { $gte: 1 } }`, a part was left out. Such a filter can now return other rows: fewer in most cases, more inside `$nor`.

- e8c9ff7: `readParquet` refuses two kinds of column that it read as wrong values: a MAP whose key and value fields have the same name (it gave `[null, null]` pairs), and a DECIMAL that holds a number with more digits than the column declares. The error names the column. To read the rest of such a file, leave the column out with `columns`.
- 019a555: **Fixes wrong results.** A struct with two fields of one name throws. A cell is an object, so it kept only the last of the two values, without an error. This goes for structs in a list, struct or map too, and for reading Parquet. A column that is not used is not checked: leave it out with `drop()` before `filter`, `sortBy` or `join`, or with `columns` when reading Parquet, to use the others. `toIPC()` still writes such a column as it is.
- Updated dependencies [d319290]
- Updated dependencies [df724a7]
- Updated dependencies [e80cc71]
- Updated dependencies [916a4ee]
- Updated dependencies [c54b4a2]
- Updated dependencies [e6fdae5]
- Updated dependencies [ea1edfb]
- Updated dependencies [b3f9740]
- Updated dependencies [9071b17]
- Updated dependencies [959ad01]
- Updated dependencies [259a4b4]
- Updated dependencies [0901ae3]
- Updated dependencies [c42cd2e]
- Updated dependencies [024254d]
- Updated dependencies [573175b]
- Updated dependencies [a514926]
- Updated dependencies [26ed8ed]
- Updated dependencies [019a555]
- Updated dependencies [abdfd9d]
  - @johnhenry/math-plus-frame-arrow@0.1.0

## 0.0.5

### Patch Changes

- d122aef: Published declarations no longer import `./x.ts` (closes #157). tsc's `rewriteRelativeImportExtensions` rewrites `.ts` specifiers to `.js` in emitted JS but not in emitted `.d.ts`, so `dist/*.d.ts` referenced files that aren't in the package, and Deno's type check failed on them. Every package's build now runs `scripts/rewrite-dts-extensions.mjs` after `tsc`:

  - relative `.ts` / `.mts` / `.cts` specifiers in `dist/**/*.d.ts` become `.js` / `.mjs` / `.cjs` (as in laya-js),
  - each `dist/*.js` with a declaration file starts with `// @ts-self-types="./x.d.ts"` (after the `#!` line of a bin), so Deno finds the types when it loads `dist/` as plain files or from a URL instead of through `npm:`. Source maps are shifted by the inserted line.

  No runtime change. The manifest drift test checks every built `dist/` for both.

- Updated dependencies [d122aef]
  - @johnhenry/math-plus-frame-arrow@0.0.5

## 0.0.4

### Patch Changes

- Updated dependencies [71fa3f0]
  - @johnhenry/math-plus-frame-arrow@0.0.4

## 0.0.3

### Patch Changes

- Updated dependencies [739e3be]
  - @johnhenry/math-plus-frame-arrow@0.0.3

## 0.0.2

### Patch Changes

- 80123df: Republish with an npm provenance attestation. The previous versions were published from a local machine on 2026-09-23 without provenance (the CI `NPM_TOKEN` secret had expired). No code changes.
- Updated dependencies [80123df]
  - @johnhenry/math-plus-frame-arrow@0.0.2

## 0.0.1

### Patch Changes

- 5d7172b: Lower `engines.node` from `>=26.0.0` to `>=24.0.0`. Nothing in these packages needs Node 26: the full test suite passes on Node 24.9, and CI now tests Node 24. Every suite also runs under Bun 1.2.17 (`npm run test:bun`).

  `@johnhenry/math-plus-frame-parquet`: `scanParquet`/`scanParquetLazy` now accept an absolute file path without wildcards under Bun. Bun 1.2's `fs.promises.glob` returns no matches for such a path, so a pattern with no glob metacharacters is now resolved with `stat` on every runtime.

- Updated dependencies [5d7172b]
- Updated dependencies [e9b691d]
  - @johnhenry/math-plus-frame-arrow@0.0.1

## 0.0.3

### Patch Changes

- @johnhenry/math-plus-frame-arrow@1.0.0

## 0.0.2

### Patch Changes

- Updated dependencies [7b0ced4]
  - @johnhenry/math-plus-frame-arrow@0.1.0
