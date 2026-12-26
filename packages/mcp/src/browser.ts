/**
 * The package entry for the `browser` condition (issue #291): the names of index.ts without a Node built-in. The
 * tools are the same. There are no skills, which are files, so `createServer()` gives what `buildServer()` gives, as
 * index.ts does where it is not loaded from a file.
 */
import type { McpServer } from "@modelcontextprotocol/server";
import { buildServer } from "./server.ts";
import type { SkillsCatalog } from "./skills.ts";

export { buildServer, registerMathTools } from "./server.ts";

export const skillsDir: string | undefined = undefined;

export async function loadSkills(): Promise<SkillsCatalog> {
  throw new Error("bundled skills are not available in a browser");
}

export async function createServer(catalog?: SkillsCatalog): Promise<McpServer> {
  const server = buildServer();
  catalog?.attach(server);
  return server;
}
