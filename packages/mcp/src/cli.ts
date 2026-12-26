#!/usr/bin/env node
/**
 * `npx @johnhenry/math-plus-mcp` / `@johnhenry/math-plus-mcp`: run the server over stdio -- the
 * transport every MCP host (Claude Code/Desktop, `claude mcp add`, etc.)
 * speaks natively. No flags in v1: the tool set is fixed and stateless. Also serves the bundled
 * skills (Skills extension) to clients that speak it.
 */
import { StdioServerTransport } from "@modelcontextprotocol/server/stdio";
import { createServer } from "./skills.ts";

const server = await createServer();
await server.connect(new StdioServerTransport());
