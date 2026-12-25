---
"@johnhenry/math-plus-frame-arrow": patch
"@johnhenry/math-plus-frame-parquet": patch
"@johnhenry/math-plus-tensor-autograd": patch
"@johnhenry/math-plus-mcp": patch
---

**Fixes wrong results.** A column called `__proto__` is kept like any other. `Frame.fromCSV`, `readParquet`, `scanParquet`, `rename`, `withColumns`, `groupBy`, `join` and every step that builds the rows again lost it, and often the other columns too, without an error. The same goes for a struct field with that name.

**The order of columns changes** when some have names such as `1` and `2`: they now keep their place. Until now a step such as `rename` or `filter`, and reading CSV or Parquet, put them first in `toArrow()`, `toCSV()` and `toIPC()`. Check code that takes such columns by position. The keys of a row object still come in JavaScript's order.

Also fixed:

- `writeParquet` of a frame with a column called `constructor` or `toString` next to a list, struct or map.
- A struct cell without one of its fields, as in `fillNull({ s: { a: "x" } })`, has null there. A number was 0, and a field called `constructor` got the function that every object inherits.
- tensor-autograd: `io.loadCheckpoint` refused a tensor called `constructor` or `toString` as a duplicate, and it and the safetensors functions lost one called `__proto__`.
- mcp: `tensor_pipeline` skipped the operation `constructor` instead of refusing it.
- `readParquet` with a `filter` on a column that the file does not have says which columns there are, as it does for `columns`.

In code that names the column, write `{ ["__proto__"]: ... }`: without the brackets JavaScript sets the prototype of the object.
