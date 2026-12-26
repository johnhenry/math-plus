# @johnhenry/math-plus-frame-arrow

[![npm version](https://img.shields.io/npm/v/%40johnhenry%2Fmath-plus-frame-arrow.svg)](https://www.npmjs.com/package/@johnhenry/math-plus-frame-arrow)
[![license](https://img.shields.io/npm/l/%40johnhenry%2Fmath-plus-frame-arrow.svg)](../../LICENSE)

Immutable, expression-oriented `Frame`/`Series` dataframes on Apache Arrow.
Build a lazy plan with a Polars-style expression algebra; nothing executes
until you cross a materialization boundary.

## Install

```bash
npm install @johnhenry/math-plus-frame-arrow
```

Depends on `apache-arrow` (exact-pinned). `@johnhenry/math-plus-tensor-core`
is an *optional* peer — only needed for `toTensor()`, loaded via dynamic
import.

## Quick start

```js
import { col, fn, Frame, lit } from "@johnhenry/math-plus-frame-arrow";

const frame = Frame.fromCSV(csvText); // or Frame.fromArrow(table) / Frame.fromIPC(bytes)

// Lazy: none of this touches data yet
const adults = frame.filter(col("age").gte(18).and(col("active").eq(true)));

// Whole-column broadcast aggregates
const withDeviation = frame.withColumns({
  deviation: col("score").sub(fn.mean(col("score")).overAll()),
});

// groupBy/aggregate
const grouped = frame
  .groupBy("region")
  .aggregate({ n: fn.count(), total: fn.sum(col("amount")), avg: fn.mean(col("amount")) })
  .sortBy("region");

grouped.toRows(); // materializes here
// [{ region: "east", n: 2n, total: 20, avg: 20 }, ...]  <- count is a bigint
```

## API surface

- **Construction:** `Frame.fromArrow` / `fromIPC` / `fromCSV` (RFC-4180 +
  dtype inference) / `fromLazySource` / `concat`. The constructor is private.
- **Lazy plan ops:** `select`, `drop`, `rename`, `withColumns`, `filter`,
  `sortBy` (+ `desc()`), `limit`, `slice`, `groupBy(...).aggregate(...)`,
  `join(other, { on, how, suffix })`, `dropNull`, `fillNull`.
- **Materialization:** `collect()` (memoized), `collectAsync()` (required for
  lazy sources, e.g. frame-parquet's lazy scan). `length`, `toRows`,
  `toArrow`, `toCSV`, `toIPC`, `nullCount`, `getSeries`, `toTensor` all
  collect implicitly; `schema`/`columns` never do (metadata-only).
- **Expressions:** `col`, `lit`, comparison/logical/arithmetic combinators,
  aggregates `fn.count/sum/mean/stddev` (+ `.overAll()`), `fn.month`, and 41
  scalar math functions (`sin`…`relu`; note `ln`, not `log`, matching
  `@johnhenry/math`'s `Symbolic` names 1:1).
- **`Series`:** `toArray`, `get`, `isNull`, `fillNull`, `unique`,
  `valueCounts`, `cast` (numeric↔numeric or utf8↔dictionary only),
  `toDates` (documented lossy), `toTensor`.
- **Safety:** unsupported Arrow types throw `UnsupportedTypeError` at
  inspection time; `stringifyRows`/`bigintSafeReplacer` for JSON with int64s.

## Column types

`bool`, `int8`…`int32`, `uint8`…`uint32`, `int64`, `uint64`, `float32`,
`float64`, `utf8`, `dictionary` (of utf8), `timestamp_ms`, `timestamp_us`,
`timestamp_ns`, `date32`, `decimal128`, and `list`, `struct` or `map` of those, up to two
levels deep (`list<struct<...>>`, `struct<list<...>>`, `map<utf8, list<...>>`).
A struct with two fields of one name is refused, because a cell is an object.

| Column | A cell reads as | In `toCSV()` |
|---|---|---|
| `date32` | the stored day count: a `number` of days since 1970-01-01 | `2024-03-01` |
| `timestamp_ms`/`_us`/`_ns` | the stored epoch value in that unit, a `bigint` | ISO 8601, `Z` |
| `int64`, `uint64` | `bigint` | decimal |
| `decimal128` | the exact decimal text with every fraction digit: `"1.10"` for scale 2 | the same text |
| `map` | an array of `[key, value]` pairs, in stored order | JSON |

`new Map(cell)` gives a lookup by key. The pairs keep what an object or a
`Map` loses: the type of the key, the order, and repeated keys. A map key
cannot be null or nested, and as join or group keys two maps are equal when
they hold the same pairs in the same order.

A comparison on a `list`, `struct` or `map` column (`col("m").eq(...)`) throws.
Filter the rows instead:
`frame.toRows().filter((row) => row.m?.some(([key]) => key === "a"))`.

A value inside a `list`, `struct` or `map` cell reads the same way; `toCSV()` writes
such a cell as JSON, with every `bigint` as a string.

`series.toDates()` turns a timestamp or `date32` column into `Date`s (for a
date, UTC midnight). To build a day count from a `Date`, use
`Math.floor(date.getTime() / 86400000)`. date64, time, duration,
decimal256 and a third nesting level still throw `UnsupportedTypeError`.

Text is what is stored, also when it starts with a byte order mark (U+FEFF).
Only `Frame.fromCSV` leaves out one mark, at the very start of the file: Excel
writes it there with "CSV UTF-8".
Arrow JS drops that mark, so a cell that you read from the table of `toArrow()`,
or from `series.toVector()`, does not have it.

A list or struct cell is a plain array or object at every level. In
`frame.schema`, a `list` column has its item type in `itemDType` (a tag) and
`item` (the full description), a `struct` column its fields in `structFields`, a `map` column its
types in `mapKey` and `mapValue`.

If you `switch` over the exported `DType` type exhaustively, add cases for
`"date32"`, `"timestamp_ns"`, `"uint64"`, `"map"` and
`"decimal128"`.

## Traps

- **int64 and uint64 are `bigint` everywhere.** `toRows()` yields `2n`; plain
  `JSON.stringify` on those rows **throws** — use `stringifyRows()`.
- **Column names are unique, and every name must exist.** A step that would give
  two columns one name (`join`, `rename`, `aggregate`) throws, as does a table,
  CSV text or Arrow file that has a name twice. For a CSV header with repeated
  or several empty names (commas at the end of the lines), give the names:
  `Frame.fromCSV(text, { header: ["a", "b", "x", "y"] }).drop("x", "y")`.
  They replace the header row. When the file has no header row, pass
  `hasHeader: false` too, or the first row of data is taken for one. When a second `join` meets a
  `_right` from the first, pass another `suffix`. `select`, `drop`, `rename`,
  `sortBy`, `dropNull`, `groupBy` and `join` throw for a column that does not
  exist. To drop a column that may be missing:
  `frame.drop(...["tmp"].filter((name) => frame.columns.includes(name)))`.
  Any text is a name, also `__proto__`: write `rename({ ["__proto__"]: "b" })`,
  with the brackets, or JavaScript sets the prototype of the object. Copying a
  row that has this key with `Object.assign({}, row)` or a deep merge changes the
  prototype of your copy, as with an object from `JSON.parse`; `{ ...row }` does not.
- **Nulls:** comparisons on null return null, so null rows never pass a
  filter. `sortBy` puts nulls last in *both* directions. `fn.count()` counts
  nulls; `sum`/`mean` skip them; `stddev` is sample (ddof=1). Null join keys
  never match — not even null-to-null, even under outer join (issue #102).
- **Column pruning is real** — `select()` before `toRows()` can avoid
  decoding an unsupported column entirely. But **`join` does not prune**:
  both sides execute with all columns regardless of downstream `select`.
- **Timestamps:** exact bigint epoch via `toRows()`/`Series.toArray()`, but
  *inside expression evaluation* they pass through epoch-ms numbers — a
  `timestamp[us]` or `[ns]` predicate silently loses sub-ms precision. `fn.month` uses
  the UTC calendar, ignoring tz metadata. (`groupBy`, `join` and `sortBy`
  compare timestamps exactly in every unit.)
- **Join and group keys are compared by exact value,** also inside a `list`
  or `struct`: an `int64` `1n` matches a `float64` `1.0`, but large integers
  are never rounded to match.
- **Join keys of different types:** the key column of a `right` or `outer` join
  has the left frame's type, and a key only the right frame has is converted
  to it exactly (`timestamp_us` 7 is `timestamp_ns` 7000). A key that type
  cannot hold throws a `RangeError` naming the column and both types. The same
  goes for the inner types of `list` and `struct` keys; two structs need the
  same field names in the same order.
- **Dates are day counts in expressions too:** `col("d").gte(19783)`.
  Comparing a `date32` column with a timestamp column compares days with
  milliseconds; nothing converts for you. `fn.month` accepts both.
- **decimal128 cells are text,** so `"9.00" < "10.00"` is false in your own
  code. Inside a Frame they go by value: `sortBy`, `join`, `groupBy` and
  comparisons (`col("price").gt(9)`, `.eq("10.0")`) are exact. Arithmetic,
  `fn.sum`/`mean`/`stddev`, `cast` and `toTensor` throw on a decimal column;
  convert it yourself, for example with `toArray().map(Number)`, which rounds.
  A new value (`fillNull`) may be text, a `bigint` or a number, and must fit
  the column's precision and scale.
- **uint64 never wraps:** arithmetic on two 64-bit integer columns, at least
  one of them `uint64`, stays exact and throws if a result is outside
  0…2^64−1. Cast to `int64` or `float64` first if you need negatives.
- **Bare aggregates outside `groupBy`/`.overAll()`** throw — but only at
  collect time, not when you build the plan.
- **`toTensor()`** rejects nulls ("call `.fillNull(...)` first") and
  non-numeric dtypes; `Frame.toTensor()` promotes every column to one dtype
  (default `float64`, `[rows, cols]` row-major) without range re-validation.
- Arithmetic on a non-numeric column throws instead of writing NaN
  (issue #102). `Frame.concat` papers over apache-arrow's zero-row
  `Table.concat` breakage (issue #31).
- **`concat` needs the same columns with the same types**, in any order; it
  throws otherwise, also for a frame without rows and for a column that nothing
  uses later. Types differ too when only the time zone, a decimal's digits, the
  type inside a list, struct or map, or the order of a struct's fields differs.
  Nothing is converted for you. To convert a numeric or text column first
  (`Table` is apache-arrow's):
  `Frame.fromArrow(frame.toArrow().assign(new Table({ v: frame.getSeries("v").cast("float64").toVector() })))`.

## Tests

`npm test` — includes byte-level pruning proofs, null-semantics regression
tests for issue #102, and pyarrow round trips for the date, nanosecond and
uint64 columns (skipped without a Python that has pyarrow, see
[docs/TESTING.md](../../docs/TESTING.md)).

## Provenance

Part of the [math-plus](https://github.com/johnhenry/math-plus) monorepo —
the Arrow-backed tabular half of the family. Parquet I/O lives separately in
`@johnhenry/math-plus-frame-parquet`. Family docs:
<https://opensource.johnhenry.me/math/>.
