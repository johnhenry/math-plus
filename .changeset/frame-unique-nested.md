---
"@johnhenry/math-plus-frame-arrow": patch
---

**Fixes wrong results.** `Series.unique()` and `Series.valueCounts()` tell apart `NaN`, `Infinity`, `-Infinity` and null inside a list or struct. They were counted as one value. Both now use the comparison that `groupBy` uses.
