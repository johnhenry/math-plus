---
"@johnhenry/math-plus-mcp": minor
---

Migrate to `@modelcontextprotocol/server` 2.x (zod 4) and serve skills through the MCP Skills extension (SEP-2640).

- Tool names, descriptions, argument shapes and results are unchanged; a baseline fixture captured from the 1.x server is tested against both 2025-era and 2026-07-28 clients. Tool input JSON Schemas now come from zod 4, so they gain harmless extras (`propertyNames` on `variables`, safe-integer `minimum`/`maximum` on integer fields). Wording of protocol-level argument-validation errors now comes from the new SDK.
- New skills bundled in the package (`skills/`): `math-plus-mcp`, `math-plus-symbolic`, `math-plus-numeric`. The CLI (`math-plus-mcp`) serves them to clients that support the extension.
- New exports `createServer()` (async; tools plus skills, tools only when the module is not loaded from a `file:` URL, e.g. over https from JSR), `loadSkills()` (async) and `skillsDir` (`undefined` off `file:`). The skills code is imported lazily, so `buildServer()` stays free of `node:fs`. `buildServer()` is unchanged: synchronous, tools only, no skills.
- Breaking for programmatic consumers who pass their own transport or SDK objects: the returned `McpServer` is now the 2.x class, so connect it with 2.x transports (`@modelcontextprotocol/server/stdio`, `InMemoryTransport` from `@modelcontextprotocol/server`) and use `@modelcontextprotocol/client` for clients. The `@modelcontextprotocol/sdk` 1.x dependency is removed.
