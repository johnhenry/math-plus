---
"@johnhenry/math-plus-frame-arrow": patch
---

`limit()` and `slice()` work on a frame from an Arrow table that has a schema but no record batch. They threw "Cannot read properties of undefined (reading 'slice')".
