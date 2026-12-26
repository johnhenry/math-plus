---
"@johnhenry/math-plus-frame-arrow": patch
---

**Fixes wrong results.** A dictionary cell whose index is not in the dictionary throws an error that names the column and the index, for every index type. It used to read as an empty text or as null. Cells under a null list, struct or map are not looked at. `Frame.fromArrow`, `Frame.fromIPC` and a lazy source look at every index once for this.
