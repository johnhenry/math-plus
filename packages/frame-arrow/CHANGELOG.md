# @johnhenry/math-plus-frame-arrow

## 0.3.0

### Minor Changes

- 1b29188: Needs Node 26 or newer.

### Patch Changes

- Updated dependencies [1b29188]
  - @johnhenry/math-plus-special@0.2.0

## 0.2.0

### Minor Changes

- 97b5f34: **Fixes wrong results.** A comparison on a list, struct or map column in a Frame expression throws. `frame.filter(col("m").eq(lit("a")))` on a map column gave no rows, without an error, whatever the map holds. Filter the rows instead: `frame.toRows().filter((row) => row.m?.some(([key]) => key === "a"))`.

  **Breaking:** a comparison with the text that Arrow prints for a cell, such as `col("tags").eq("[1,2]")`, or of such a column with itself, used to match and throws now. `select`, `sortBy`, `join`, `groupBy` and `fn.count(col("m"))` on these columns work as before.

  If you also use `math-plus-frame-parquet`, update both together, so that there is one copy of `math-plus-frame-arrow`.

## 0.1.3

### Patch Changes

- 7adcc53: `Frame.fromCSV` leaves out one byte order mark (U+FEFF) at the start of the text, as Excel writes it with "CSV UTF-8". It used to stay in the first column name: the file `id,x` gave a column that prints as `id` but that `getSeries("id")` does not find, and a quoted first name kept its quotes or made the call throw. If you worked around this with `getSeries("\uFEFFid")` or by renaming that column, use the plain name now. `toCSV` puts a first column name that itself starts with that character in quotes, so that it still reads back.

  A name in `header` that is not a string, such as `undefined`, throws a `TypeError`; it used to give a column called "undefined". `Frame.fromCSV(text, null)` is the same as no options; it used to throw "Cannot destructure property 'header'".

## 0.1.2

### Patch Changes

- a81f07a: **Fixes wrong results.** Text that starts with a byte order mark (U+FEFF) keeps it. Every cell that a Frame read lost it, so `writeParquet` and `toCSV()` changed the data, and `filter`, `sortBy`, `groupBy`, `join` and `unique` treated the text with and without the mark as equal. This also holds for text in a dictionary column and inside a list, struct or map. Cells that you read from `toArrow()` yourself still lose the mark: that is how Arrow JS reads text.
- 269f897: **Fixes wrong results.** A dictionary cell whose index is not in the dictionary throws an error that names the column and the index, for every index type. It used to read as an empty text or as null. Cells under a null list, struct or map are not looked at. `Frame.fromArrow`, `Frame.fromIPC` and a lazy source look at every index once for this.

## 0.1.1

### Patch Changes

- 4773c10: A dictionary column with int64 or uint64 indices, as pyarrow can write, can be read. `toRows()`, `getSeries()` and most steps threw "Cannot mix BigInt and other types". `Frame.fromArrow`, `Frame.fromIPC` and a lazy source now turn such indices into int32, so `toArrow()` and `toIPC()` give int32 indices too. An index outside the dictionary throws an error that names the column. Other tables are not changed or copied.
- 5cd5d91: A column or struct field whose name is empty keeps it through `toIPC()` and `Frame.fromIPC()`. It came back as `null`, so `getSeries("")` failed. Such a column is common in CSV files with an index. A file that an earlier version wrote still reads as `null`, because it does not have the name.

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

- 9071b17: `groupBy` and `join` compare keys by exact value.

  - `groupBy` on a `timestamp_ms` or `timestamp_us` column works; it threw a `TypeError`. On a `list` column it returned wrong keys (`[0, 0]` for `[1, 2]`); it now returns the keys themselves. On a `struct` column it put `NaN` and null inside the struct in one group. Both threw when they held `int64` values, and now work.
  - **Fixes wrong results.** `groupBy` on a `float32` or `float64` column no longer puts `NaN` and null in one group. Up to 0.0.5 the keys `NaN`, null, `NaN` gave one group with 3 rows; they now give one with 2 and one with 1.
  - `join` no longer matches different `int64` keys above 2^53 that round to the same number, and an `int64` key matches a `float64` key only when the values are equal (`1n` and `1.0` still match). Joining on a `list` or `struct` that holds `int64` values works; it threw.
  - In a right or outer join on `list` or `struct` keys with different inner types, a key that only the right frame has is converted exactly to the left type, or throws a `RangeError` that names both types. It was copied unconverted, so `[2.5]` could become `[2]`.

  A join that relied on two rounded keys matching now returns fewer rows; convert both key columns to `float64` first to keep the old result.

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

- e80cc71: `concat` gives a column that is nullable when it is nullable in any of the frames, also for the fields inside a list, struct or map. It took this from the first frame, so a result with nulls could say `nullable: false`: `writeParquet` threw "parquet expected integer value, got null", and the schema that `toIPC()` wrote was wrong.

  `toArrow()` and `toIPC()` say `nullable` for a column exactly when `.schema` does. After `filter`, `sortBy`, `withColumns` and the other steps that build the rows again they said it for every column.

- 916a4ee: **Fixes wrong results.** `concat` pairs columns by name. It paired them by position, without an error, so when the frames had their columns in a different order the values of the later frames ended up in the wrong columns: `{ a: 1, b: 10 }` with `{ a: 3, b: 30 }` selected as `("b", "a")` gave a second row of `a = 30, b = 3`. It also happened to frames with the same column order when only some columns were used afterwards (`select`, `groupBy`) and one of the frames was sorted, filtered or grouped; a grouped frame could also give nulls. Every published version up to now, 0.0.0 to 0.0.5, is affected. Results of a `concat` made with those versions should be checked.
- c54b4a2: **Fixes wrong results.** `concat` throws when the frames do not have the same columns with the same types. Only `.columns` and `.schema` checked the names, and nothing checked the types, so `toRows()`, `toCSV()`, `toIPC()` and `writeParquet` returned wrong data without an error:

  - `{ a: 1, b: 2 }` with `{ a: 3, c: 4 }` lost the 4. In 0.0.5 columns were paired by position, so the 4 ended up in column `b`.
  - `int32` with `float64`, a number with text, or `timestamp_ms` with `timestamp_us` gave other values than the frames held.

  The check covers frames without rows, `collectAsync()`, columns that nothing uses later, types inside lists, structs and maps, time zones and the digits of a decimal. The error names each column with both types and says how to convert it. `scanParquet` and `scanParquetLazy` combine files with `concat`, so files with different columns or types now throw too, as soon as they are scanned. The error names the files and the `columns` that they share, to pass as an option.

  The schema of `scanParquetLazy(pattern, { columns })` lists only those columns, and an unknown name in `columns` throws at once. It listed every column of the file.

- b3f9740: `toIPC()` of a frame without rows writes a file that pyarrow can open when a column is dictionary-encoded, or holds a dictionary inside a list or struct. pyarrow refused it with "Dictionary with id 0 not found". Batches without rows are no longer written at all.
- 959ad01: `toIPC()` writes a frame whose rows come from frames with different dictionaries, as after `concat` of two frames with a `dictionary` column, or of a frame with its own `filter`. It threw "The Arrow File format does not support replacement dictionaries". The values are put in one dictionary when the file is written, also inside lists, structs and maps. When they are more than the column's number type can hold (128 for `int8`), the file uses `int32`.
- 259a4b4: `collectAsync()` no longer throws "no such column" on a lazy frame when a computed column is dropped by a later `select` and `withColumns` follows, as in `lazy.withColumns({ d: col("c") }).select("b").withColumns({ x: col("b") })`.
- 0901ae3: `limit()` and `slice()` work on a frame from an Arrow table that has a schema but no record batch. They threw "Cannot read properties of undefined (reading 'slice')".
- c42cd2e: **Fixes wrong results.** A frame no longer loses its rows when the only columns used afterwards are constants or counts, as in `frame.rename({ a: "b" }).withColumns({ n: lit(1) }).select("n")`. The result had 0 rows, without an error, after `rename`, `withColumns`, `fillNull` or a `filter` that uses no column, and with `scanParquetLazy`.
- 26ed8ed: `frame.columns` and `frame.schema` list the columns in the order that `select` asked for. They kept the order of the input, so after `select("c", "a")` they said `a`, `c` while the rows had `c` first. `concat` accepts frames with the same columns in any order, and gives the order of the first frame.

  **Changed column order in files and rows:** after `select("c", "a")`, `writeParquet` writes the columns as `c`, `a`; it wrote `a`, `c`. When `withColumns` follows the `select`, `toRows()`, `toCSV()` and `toIPC()` change in the same way. The values are the same. Code that reads such a file by position needs the new order.

- 019a555: **Fixes wrong results.** A struct with two fields of one name throws. A cell is an object, so it kept only the last of the two values, without an error. This goes for structs in a list, struct or map too, and for reading Parquet. A column that is not used is not checked: leave it out with `drop()` before `filter`, `sortBy` or `join`, or with `columns` when reading Parquet, to use the others. `toIPC()` still writes such a column as it is.
- abdfd9d: **Fixes wrong results.** `Series.unique()` and `Series.valueCounts()` tell apart `NaN`, `Infinity`, `-Infinity` and null inside a list or struct. They were counted as one value. Both now use the comparison that `groupBy` uses.

## 0.0.5

### Patch Changes

- d122aef: Published declarations no longer import `./x.ts` (closes #157). tsc's `rewriteRelativeImportExtensions` rewrites `.ts` specifiers to `.js` in emitted JS but not in emitted `.d.ts`, so `dist/*.d.ts` referenced files that aren't in the package, and Deno's type check failed on them. Every package's build now runs `scripts/rewrite-dts-extensions.mjs` after `tsc`:

  - relative `.ts` / `.mts` / `.cts` specifiers in `dist/**/*.d.ts` become `.js` / `.mjs` / `.cjs` (as in laya-js),
  - each `dist/*.js` with a declaration file starts with `// @ts-self-types="./x.d.ts"` (after the `#!` line of a bin), so Deno finds the types when it loads `dist/` as plain files or from a URL instead of through `npm:`. Source maps are shifted by the inserted line.

  No runtime change. The manifest drift test checks every built `dist/` for both.

- Updated dependencies [d122aef]
  - @johnhenry/math-plus-special@0.1.1

## 0.0.4

### Patch Changes

- 71fa3f0: Widen the optional tensor-core peer range to include `^0.2.0`, so tensor-core's 0.2.0 release doesn't force a major bump on its peer dependents.

## 0.0.3

### Patch Changes

- 739e3be: New zero-dependency package `@johnhenry/math-plus-special`: the canonical double-precision `erf`/`erfc`/GELU (issue #122), moved out of tensor-core so frame-arrow can depend on it without a static dependency on the tensor track. tensor-core now depends on it and re-exports every name unchanged, so its public API is unchanged. frame-arrow's `fn.erf()` now uses the canonical `erf` (~1e-15 relative) instead of its own Abramowitz & Stegun 7.1.26 copy (~1.5e-7 absolute error), so its results change in the 7th decimal place.
- Updated dependencies [739e3be]
  - @johnhenry/math-plus-special@0.1.0

## 0.0.2

### Patch Changes

- 80123df: Republish with an npm provenance attestation. The previous versions were published from a local machine on 2026-09-23 without provenance (the CI `NPM_TOKEN` secret had expired). No code changes.

## 0.0.1

### Patch Changes

- 5d7172b: Lower `engines.node` from `>=26.0.0` to `>=24.0.0`. Nothing in these packages needs Node 26: the full test suite passes on Node 24.9, and CI now tests Node 24. Every suite also runs under Bun 1.2.17 (`npm run test:bun`).

  `@johnhenry/math-plus-frame-parquet`: `scanParquet`/`scanParquetLazy` now accept an absolute file path without wildcards under Bun. Bun 1.2's `fs.promises.glob` returns no matches for such a path, so a pattern with no glob metacharacters is now resolved with `stat` on every runtime.

- e9b691d: Widen internal peer-dependency ranges to `^0.0.0 || ^0.1.0` so the 0.1.0 releases of tensor-core and safetensors stay in range (Changesets would otherwise force a major bump on every peer dependent).

## 1.0.0

### Patch Changes

- Updated dependencies [262a154]
  - @johnhenry/math-plus-tensor-core@0.2.0

## 0.1.0

### Minor Changes

- 7b0ced4: Fixes johnhenry/math-plus#86: `Frame.fromCSV()`, the reader counterpart to the existing `.toCSV()` writer -- RFC-4180 parsing (quoted fields, doubled-quote escapes, commas/newlines inside quotes, CRLF or LF) plus per-column dtype inference (bool/int64/float64/utf8, widening to the narrowest type every non-empty cell agrees on; large integers stay exact via `BigInt`, unlike a `Number()`-based parser). Ragged rows and unterminated quotes throw a clear error rather than silently mishandling the input.

  Also widens the `@johnhenry/math-plus-tensor-core` peerDependency from an exact pin (`0.1.0`) to a caret range (`^0.1.0`), a backward-compatible relaxation: the exact pin made `npm install` `ERESOLVE` for any consumer (e.g. `mallory-graph`) already depending on tensor-core via its own `^0.1.0` range, even though frame-arrow's actual coupling to tensor-core is a small, stable, dynamically-imported surface with no static or type-level dependency at all.
