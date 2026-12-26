---
"@johnhenry/math-plus-tensor-wasm": patch
---

`Kernels.load()` works when the module was loaded over http(s), for example in Deno with `jsr:` or in a browser: it fetches the `.wasm` files from where the module came from. `node:fs` is imported only when the files are read from disk. Nothing changes when the package is installed with npm.
