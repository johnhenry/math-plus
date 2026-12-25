---
"@johnhenry/math-plus-frame-arrow": patch
---

`frame.columns` and `frame.schema` list the columns in the order that `select` asked for. They kept the order of the input, so after `select("c", "a")` they said `a`, `c` while the rows had `c` first. `concat` accepts frames with the same columns in any order, and gives the order of the first frame.

**Changed column order in files and rows:** after `select("c", "a")`, `writeParquet` writes the columns as `c`, `a`; it wrote `a`, `c`. When `withColumns` follows the `select`, `toRows()`, `toCSV()` and `toIPC()` change in the same way. The values are the same. Code that reads such a file by position needs the new order.
