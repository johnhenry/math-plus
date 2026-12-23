---
"@johnhenry/math-plus-mcp": patch
---

`symbolic_taylor` keeps its `(x - center)^n` form with `@johnhenry/math` 0.4.0, whose `simplify` would otherwise expand it back into a plain polynomial.
