---
"@johnhenry/math-plus-frame-arrow": patch
---

A column or struct field whose name is empty keeps it through `toIPC()` and `Frame.fromIPC()`. It came back as `null`, so `getSeries("")` failed. Such a column is common in CSV files with an index. A file that an earlier version wrote still reads as `null`, because it does not have the name.
