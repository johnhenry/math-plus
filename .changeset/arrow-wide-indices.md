---
"@johnhenry/math-plus-frame-arrow": patch
---

A dictionary column with int64 or uint64 indices, as pyarrow can write, can be read. `toRows()`, `getSeries()` and most steps threw "Cannot mix BigInt and other types". `Frame.fromArrow`, `Frame.fromIPC` and a lazy source now turn such indices into int32, so `toArrow()` and `toIPC()` give int32 indices too. Other tables are not changed or copied.
