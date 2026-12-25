---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

Columns may now have two nesting levels: `list<struct>`, `list<list>`, `struct<list>` and `struct<struct>`. They read as plain arrays and objects at every level, work in `filter`, `sortBy`, `join`, `groupBy`, `concat` and Arrow IPC, and are read from and written to Parquet. They used to throw `UnsupportedTypeError` or `UnsupportedParquetTypeError`; a third level still does.

A `FieldDescriptor` for a list has a new field `item`, the full description of the item type. `itemDType` stays.

**Breaking:** `itemDType` can now be `"list"` or `"struct"`, so code that lists its values needs new cases.

**Breaking:** a Parquet STRUCT with a repeated field that is not in a LIST group now throws `UnsupportedParquetTypeError`; it was typed as if it were not repeated. To read the rest of such a file, leave the column out with `columns`.
