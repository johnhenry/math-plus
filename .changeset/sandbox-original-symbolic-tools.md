---
"@johnhenry/math-plus-mcp": minor
---

`symbolic_simplify`, `symbolic_differentiate`, `symbolic_integrate` and `symbolic_solve` now run in the same worker thread as the tools added in 0.3.0, so one very expensive expression (for example a tall power tower `x^x^x^...`) can no longer block the server.

**Changed behaviour:** a call to one of these four tools that needs more than 5 seconds or 256 MB now returns an `isError` result instead of running until it finishes, and under heavy load it can return the "server is busy" error. Each call also pays for a worker start. Inputs that finish within the limits give the same results and messages as before. There is no switch for the old behaviour; for an unlimited computation, call `Symbolic` from `@johnhenry/math` directly. Where no worker thread is available (a browser bundle) these tools still run inline, without a limit.
