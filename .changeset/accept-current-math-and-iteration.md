---
"@johnhenry/math-plus-mcp": patch
"@johnhenry/math-plus-adapter-math": patch
"@johnhenry/math-plus-scalar-types": patch
"@johnhenry/math-plus-data": patch
---

Accept the current releases of the sibling libraries: `@johnhenry/math` is now `^0.0.1 || ^0.4.0` (was `^0.0.1`, which only matched 0.0.1), and in `math-plus-data` `@johnhenry/iteration` is now `^0.0.0 || ^0.3.0`. On Node 26 or later, a fresh install gets math 0.4.0 and iteration 0.3.0, so `instanceof` works across a shared copy and tools such as `symbolic_simplify` include the newer math fixes. Both newer releases declare `engines.node >= 26`; the older alternative is kept for Node 24. An existing lockfile keeps the old copy until you update it.
