---
"@johnhenry/math-plus-frame-arrow": patch
---

`concat` gives a column that is nullable when it is nullable in any of the frames, also for the fields inside a list, struct or map. It took this from the first frame, so a result with nulls could say `nullable: false`: `writeParquet` threw "parquet expected integer value, got null", and the schema that `toIPC()` wrote was wrong.

`toArrow()` and `toIPC()` say `nullable` for a column exactly when `.schema` does. After `filter`, `sortBy`, `withColumns` and the other steps that build the rows again they said it for every column.
