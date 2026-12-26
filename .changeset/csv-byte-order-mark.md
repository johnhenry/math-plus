---
"@johnhenry/math-plus-frame-arrow": patch
---

`Frame.fromCSV` leaves out one byte order mark (U+FEFF) at the start of the text, as Excel writes it with "CSV UTF-8". It used to stay in the first column name: the file `id,x` gave a column that prints as `id` but that `getSeries("id")` does not find, and a quoted first name kept its quotes or made the call throw. If you worked around this with `getSeries("\uFEFFid")` or by renaming that column, use the plain name now. `toCSV` puts a first column name that itself starts with that character in quotes, so that it still reads back.

A name in `header` that is not a string, such as `undefined`, throws a `TypeError`; it used to give a column called "undefined". `Frame.fromCSV(text, null)` is the same as no options; it used to throw "Cannot destructure property 'header'".
