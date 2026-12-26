---
"@johnhenry/math-plus-mcp": minor
---

The package can be bundled for a browser again. Since 0.1.0 a bundler stopped at `node:url`, `node:fs`, `node:fs/promises` and `node:path`. There is now an entry for the `browser` condition with the same names and the same tools. It has no skills, which are files: `createServer()` gives the tools only, and `loadSkills()` rejects. The tools run on the calling thread there, without a time or memory limit.

Nothing changes on Node, Bun and Deno. If you bundle for another runtime with the `browser` condition, you get the new entry as well, so a server that needs the skills has to be bundled without that condition.
