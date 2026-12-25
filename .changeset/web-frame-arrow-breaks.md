---
"@johnhenry/math-plus-web": minor
---

**Breaking:** `frameArrow`, `@johnhenry/math-plus-web/frame-arrow` and the bundles now contain `@johnhenry/math-plus-frame-arrow` 0.1.0 and its breaking changes. For example, `select`, `drop` and `rename` throw for a column that does not exist, `concat` throws when the frames do not have the same columns with the same types, and a timestamp inside a list or struct reads as a `bigint`. That release also fixes several wrong results. Read the section 0.1.0 of the [changelog of frame-arrow](https://github.com/johnhenry/math-plus/blob/main/packages/frame-arrow/CHANGELOG.md) before you update.
