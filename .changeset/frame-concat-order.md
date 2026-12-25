---
"@johnhenry/math-plus-frame-arrow": patch
---

**Fixes wrong results.** `concat` pairs columns by name. It paired them by position, without an error, so when the frames had their columns in a different order the values of the later frames ended up in the wrong columns: `{ a: 1, b: 10 }` with `{ a: 3, b: 30 }` selected as `("b", "a")` gave a second row of `a = 30, b = 3`. It also happened to frames with the same column order when only some columns were used afterwards (`select`, `groupBy`) and one of the frames was sorted, filtered or grouped; a grouped frame could also give nulls. Every published version up to now, 0.0.0 to 0.0.5, is affected. Results of a `concat` made with those versions should be checked.
