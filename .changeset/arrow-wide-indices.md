---
"@johnhenry/math-plus-frame-arrow": patch
---

A dictionary column with int64 or uint64 indices, as pyarrow can write, can be read. `toRows()`, `getSeries()` and most steps threw "Cannot mix BigInt and other types". `Frame.fromArrow`, `Frame.fromIPC` and a lazy source now turn such indices into int32, so `toArrow()` and `toIPC()` give int32 indices too. An index outside the dictionary throws an error that names the column. Other tables are not changed or copied.
