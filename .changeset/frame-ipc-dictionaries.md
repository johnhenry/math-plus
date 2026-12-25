---
"@johnhenry/math-plus-frame-arrow": patch
---

`toIPC()` writes a frame whose rows come from frames with different dictionaries, as after `concat` of two frames with a `dictionary` column, or of a frame with its own `filter`. It threw "The Arrow File format does not support replacement dictionaries". The values are put in one dictionary when the file is written, also inside lists, structs and maps. When they are more than the column's number type can hold (128 for `int8`), the file uses `int32`.
