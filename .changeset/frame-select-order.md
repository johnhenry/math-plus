---
"@johnhenry/math-plus-frame-arrow": patch
---

`frame.columns` and `frame.schema` list the columns in the order that `select` asked for. They kept the order of the input, so after `select("c", "a")` they said `a`, `c` while the rows had `c` first. `concat` accepts frames with the same columns in any order, and gives the order of the first frame.
