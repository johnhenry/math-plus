---
"@johnhenry/math-plus-frame-arrow": patch
---

`toIPC()` of a frame without rows writes a file that pyarrow can open when a column is dictionary-encoded, or holds a dictionary inside a list or struct. pyarrow refused it with "Dictionary with id 0 not found". Batches without rows are no longer written at all.
