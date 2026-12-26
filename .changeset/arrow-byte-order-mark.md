---
"@johnhenry/math-plus-frame-arrow": patch
---

**Fixes wrong results.** Text that starts with a byte order mark (U+FEFF) keeps it. Every cell that a Frame read lost it, so `writeParquet` and `toCSV()` changed the data, and `filter`, `sortBy`, `groupBy`, `join` and `unique` treated the text with and without the mark as equal. This also holds for text in a dictionary column and inside a list, struct or map. Cells that you read from `toArrow()` yourself still lose the mark: that is how Arrow JS reads text.
