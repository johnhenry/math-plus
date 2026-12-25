---
"@johnhenry/math-plus-frame-arrow": patch
---

`concat` pairs columns by name. When one of the frames was sorted or filtered and only some columns were used afterwards (`select`, `groupBy`), the values of two columns could come back swapped, without an error.
