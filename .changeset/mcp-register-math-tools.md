---
"@johnhenry/math-plus-mcp": minor
---

Add `registerMathTools(server: McpServer): void`, a supported export that registers exactly the nine math tools on a caller-supplied `@modelcontextprotocol/server` `McpServer`. It creates no server, attaches no skills and leaves the server's name and capabilities alone. Tool names, descriptions, schemas, results and errors are identical to what `buildServer()` serves (`buildServer()` is now `new McpServer({...})` plus `registerMathTools(server)`, behaviour unchanged). Calling it twice on one server throws the SDK's duplicate-tool error.

Consumer-visible change: `@modelcontextprotocol/server` (`^2.5.0`) and `zod` (`^4.2.0`) move from `dependencies` to `peerDependencies`, so an app that passes its own `McpServer` shares a single copy. npm 7+, pnpm 8+ (default `auto-install-peers`) and Bun install peers automatically (including for `npx math-plus-mcp`); Yarn, older pnpm and `legacy-peer-deps` setups must now list both packages in their own dependencies, or the import will fail to resolve.
