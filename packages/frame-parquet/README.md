# @johnhenry/math-plus-frame-parquet

[![npm version](https://img.shields.io/npm/v/%40johnhenry%2Fmath-plus-frame-parquet.svg)](https://www.npmjs.com/package/@johnhenry/math-plus-frame-parquet)
[![license](https://img.shields.io/npm/l/%40johnhenry%2Fmath-plus-frame-parquet.svg)](../../LICENSE)

Parquet read/write for `@johnhenry/math-plus-frame-arrow`, built on
hyparquet — with *genuine* projection and predicate pushdown (statistics-based
row-group skipping and column-chunk-level fetch avoidance, proven at the byte
level in tests, not just claimed).

## Install

```bash
npm install @johnhenry/math-plus-frame-parquet
```

## Quick start

```js
import { readParquet, writeParquet, scanParquetLazy } from "@johnhenry/math-plus-frame-parquet";

// Projection + predicate pushdown (hyparquet's Mongo-style filter shapes)
const frame = await readParquet("data.parquet", {
  columns: ["id", "value"],
  filter: { value: { $gt: 5990.5 } },
});

// Glob scan, genuinely lazy row data (footers still read up front)
const lazy = await scanParquetLazy("parts/*.parquet", {});
const narrowed = await lazy.select("id", "part").collectAsync();

// Write: snappy (default), zstd, or uncompressed — verified against real pyarrow
await writeParquet(frame, "out.parquet", { compression: "zstd" });
```

## API surface

| Export | What it is |
|---|---|
| `readParquet(path, opts?)` | Local file → `Frame`, with `columns`/`filter`/`initialFetchSize` |
| `readParquetFile(asyncBuffer, opts?)` | The core — browser/edge/no-fs path |
| `scanParquet(glob, opts?)` | Multi-file, **eager** (reads and concats immediately; requires `{ columns }` for projection) |
| `scanParquetLazy(glob, opts?)` / `lazyParquetFrame(buf, opts?)` | Lazy row data via `Frame.fromLazySource`; `select()` prunes automatically; **must** use `collectAsync()` |
| `writeParquet(frame, path, opts?)` / `writeParquetBuffer(frame, opts?)` | Write with `compression` (`snappy`/`zstd`/`uncompressed`) and `rowGroupSize` |
| `UnsupportedParquetTypeError`, `mapLeafElement`, `mapTopLevelColumns` | Schema mapping utilities |

Free functions, not `Frame` methods — `Frame`'s constructor is a closed set
of entry points by design (deviation from issue #20's sketch, documented).

## Traps

- **The zstd write footgun (why this package exists in this shape):**
  hyparquet-writer with `codec: 'ZSTD'` and no registered compressor does
  not throw — it **silently writes uncompressed bytes labeled ZSTD**, which
  pyarrow then rejects. This package wires a real encoder
  (`@hpcc-js/wasm-zstd`); `hyparquet-compressors` alone is decompress-only.
- **`initialFetchSize`:** hyparquet speculatively fetches the last 512 KiB
  for the footer. For files smaller than that, "reading metadata" reads the
  whole file — swamping any pushdown savings. Set it small for small files.
- **Lazy scans read every matched footer up front** (schema can't be known
  otherwise), and `scanParquetLazy` type-maps *every* top-level column — a
  file containing an INT96 column throws immediately even if you never
  select it. The eager `readParquet` path can select *around* an unsupported
  column.
- **GeoParquet:** a geometry column throws `UnsupportedParquetTypeError`. Read the
  others with `columns`.
- **Two columns with one name:** a file that has them throws, unless `columns`
  leaves that name out. Such a file cannot be read with a `filter`.
- **Names in a `filter`:** `s.x` is the field `x` of the struct `s`, or a column
  whose own name is `s.x`. A name that the file does not have throws, and so does
  one that can mean both.
- **No file-level skipping:** neither scan does Hive-partition or
  whole-file pruning; every matched file is read on collect.
- **Sync accessors on a lazy frame throw** — use `collectAsync()`.
- **Timestamps read back as raw bigints**, not `Date` (deliberately
  overriding hyparquet's lossy `Date` parsers), in the column's own unit:
  ms, µs or ns.
- **DATE columns read back as day counts** (`date32`: days since 1970-01-01,
  a `number`), and UINT_64 columns as `bigint`. A `filter` uses the same
  values, `{ day: { $gte: 19783 } }`, or a `Date`, which is turned into the unit
  of the timestamp or date column. A date counts as midnight UTC, so a `Date`
  with a time of day never equals one, and a timestamp without a time zone counts
  as UTC. A `Date` on any other column throws.
- **Text in files from version 0.0.5 or earlier:** the minimum and maximum of a
  text column can be wrong when the text is longer than 16 bytes and has
  characters outside ASCII, or when emoji and characters such as `～` are in one
  row group. `readParquet` does not use them, so a `filter` finds
  every row but skips no row groups by such a column. The same goes for other
  files whose `created_by` is "hyparquet". Write the file again to have right ones.
- **Nanosecond timestamps keep only "UTC or not".** A column with any
  timezone is written as UTC-adjusted and reads back with timezone `UTC`; a
  naive one stays naive. INT96 columns still throw.
- **TIME columns have no type of their own.** With only the logical annotation
  (what pyarrow writes) they read as the raw count in an `int32` or `int64`
  column; with the older `TIME_MILLIS`/`TIME_MICROS` annotation they throw.
- **MAP columns read as arrays of `[key, value]` pairs** (`map`), so keys keep
  their type and order and repeated keys are not lost. Lists, structs and maps
  may be nested two levels deep. A `filter` on a MAP column throws, also when
  `columns` leaves it out, and the Frame's own `filter` cannot compare a map
  either. Read the column and filter the rows:
  `frame.toRows().filter((row) => row.m?.some(([key, value]) => key === "a" && value === 1))`.
- **DECIMAL columns read as exact decimal text** (`decimal128`, up to 38
  digits), and are written as DECIMAL in 16 bytes. A `filter` on a DECIMAL
  column throws, also when `columns` leaves it out; read it and use the Frame's
  own `filter`, which compares exactly. For a decimal inside a list, struct or map,
  filter the rows of `toRows()`, where it is text. Files written here carry no minimum and maximum for such
  columns, so a reader cannot skip row groups by them. DECIMAL stored as
  BYTE_ARRAY still throws.
- **Conditions in a `filter`:** `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`,
  `$in`, `$nin` and `$not`, or a plain value, which means `$eq`. Any other
  operator throws, and so do `{}` and bytes as a condition.
- **Nulls in a `filter`:** `$gt`, `$gte`, `$lt` and `$lte` never match a null.
  `$not` and `$nor` around them do: `{ a: { $not: { $gte: 0 } } }` also returns
  the rows where `a` is null, unlike SQL, pyarrow and the Frame's own `filter`.
  Add `{ a: { $ne: null } }` with `$and` to leave them out.
- **Files with different columns or types:** `scanParquet` and
  `scanParquetLazy` throw when the files do not have the same columns with the
  same types, also when nothing uses the columns that differ. The error names
  the files and the `columns` to pass: the ones that all the files share.
- **Dictionary asymmetry:** a `dictionary` column writes as plain STRING and
  reads back `utf8` (Parquet dictionary encoding is page-level, not
  schema-level) — documented v1 simplification.

## Tests

`npm test` — byte-counting `AsyncBuffer` wrappers prove pushdown (filtered
read < 30% of full-read bytes), nested list/struct round-trips with nulls at
every level (issue #30), and write-compatibility checks against real pyarrow.

## Provenance

Built from the issue #20 Parquet bakeoff (hyparquet chosen over parquet-wasm)
and issue #32 (lazy scan). Part of the
[math-plus](https://github.com/johnhenry/math-plus) monorepo; family docs at
<https://opensource.johnhenry.me/math/>. Python-side interop lives in
`johnhenry-math-plus-interop` (PyPI).
