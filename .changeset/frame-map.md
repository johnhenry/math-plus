---
"@johnhenry/math-plus-frame-arrow": minor
"@johnhenry/math-plus-frame-parquet": minor
---

New column type `map`, for Arrow map columns and Parquet MAP columns, which used to throw. A cell is an array of `[key, value]` pairs in stored order, so keys keep their type and repeated keys are kept; `new Map(cell)` gives a lookup. Maps are read, written, filtered along, sorted along, joined, grouped by and concatenated like the other nested types, with a value up to one nesting level of its own (`map<utf8, list<int64>>`).

**Breaking for TypeScript users:** `DType` has a new member `"map"`, so a `switch` that lists every dtype needs a new case. `FieldDescriptor` has `mapKey` and `mapValue`.
