---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

**Fixes wrong results.** A column is no longer lost because another one has the same name. These now throw; they kept one of the two columns, without an error:

- two joins in a row that both add `id_right`, or any `join` whose suffixed name is taken. Pass another suffix, as in `join(other, { on: "k", suffix: "_right2" })`, or rename the column first.
- `rename` to the name of another column. Swapping two names in one call still works.
- `groupBy("k").aggregate({ k: ... })`, where the aggregate replaced the key.
- `Frame.fromArrow`, `fromIPC` and `fromLazySource` with a name that occurs twice, `fromCSV` with a repeated or a second empty name in the header (see below), and `readParquet` for such a file. With `columns`, a Parquet file can still be read without those columns.

New: `Frame.fromCSV(text, { header: ["a", "b", "x", "y"] })` uses these names in place of the header row, for files whose header repeats a name or ends in commas; add `.drop("x", "y")` for columns you do not need. The error prints this call with names filled in. For a file without a header row, pass `hasHeader: false` too: then the first row is data.

**Breaking:** `select`, `drop` and `rename` throw for a column that does not exist, and list the columns that do. They ignored it, so a typing error went unnoticed, and `rename({ missing: "b" }).select("b")` gave rows without `b`. If a column may be missing, filter the names first: `frame.drop(...names.filter((name) => frame.columns.includes(name)))`. `sortBy`, `dropNull`, `groupBy` and `join` already threw when the rows were used; they now do so for `.columns` and `.schema` too, and `collectAsync()` throws before it reads anything.

Also fixed: `rename({ ... })` and `fillNull({ ... })` on a frame with a column called `toString` or `constructor`; and `select("a", "a")` and `groupBy("k", "k")` give the column once in `toArrow()`, `toCSV()` and `toIPC()` too.
