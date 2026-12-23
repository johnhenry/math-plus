---
"@johnhenry/math-plus-tensor-core": patch
---

`Tensor.from` now throws a `TypeError` for nested arrays instead of returning a tensor filled with `NaN`. Pass a flat array and `.reshape()` it.
