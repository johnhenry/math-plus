---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

**Fixes wrong results.** A column is no longer lost because another one has the same name. These now throw; they kept one of the two columns, without an error:

- two joins in a row that both add `id_right`, or any `join` whose suffixed name is taken. Pass another suffix, as in `join(other, { on: "k", suffix: "_right2" })`, or rename the column first.
- `rename` to the name of another column. Swapping two names in one call still works.
- `groupBy("k").aggregate({ k: ... })`, where the aggregate replaced the key.
- `Frame.fromArrow`, `fromIPC` and `fromLazySource` with a name that occurs twice, `fromCSV` with a repeated or a second empty name in the header, and `readParquet` for such a file. With `columns`, a Parquet file can still be read without those columns.

**Breaking:** `select`, `drop` and `rename` throw for a column that does not exist, and list the columns that do. They ignored it, so a typing error went unnoticed, and `rename({ missing: "b" }).select("b")` gave rows without `b`. If a column may be missing, filter the names first: `frame.drop(...names.filter((name) => frame.columns.includes(name)))`. `sortBy`, `dropNull`, `groupBy` and `join` already threw when the rows were used; they now do so for `.columns` and `.schema` too, and `collectAsync()` throws before it reads anything.

Also fixed: `rename({ ... })` and `fillNull({ ... })` on a frame with a column called `toString` or `constructor`; and `select("a", "a")` and `groupBy("k", "k")` give the column once in `toArrow()`, `toCSV()` and `toIPC()` too.
