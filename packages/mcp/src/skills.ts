/** The bundled skills, and the server that has them. Needs Node's file system, so browser.ts replaces this module. */
import * as nodeUrl from "node:url";
import type { McpServer } from "@modelcontextprotocol/server";
import type { SkillsExtension } from "@modelcontextprotocol/server/ext/skills";
import { buildServer } from "./server.ts";

/** Directory holding the skills served over the Skills extension. Resolved relative to
 * this module (`src/` in the repo, `dist/` once built), never the working directory,
 * and shipped in the npm package via `files`. `undefined` when the module is not loaded from
 * a `file:` URL (for example imported over https from JSR by Deno): there is no directory to
 * read then, and {@link createServer} degrades to tools only instead of failing at import. */
export const skillsDir: string | undefined = (() => {
  const url = new URL("../skills", import.meta.url);
  return url.protocol === "file:" ? nodeUrl.fileURLToPath(url) : undefined;
})();

/** The loaded skill catalog (attach it to any number of servers). */
export type SkillsCatalog = Awaited<ReturnType<typeof SkillsExtension.load>>;

/** Load the bundled skills. Strict: a malformed skill fails loudly instead of being skipped. */
export async function loadSkills(): Promise<SkillsCatalog> {
  if (skillsDir === undefined) throw new Error("bundled skills are not available: this module was not loaded from a file: URL");
  const [{ SkillsExtension }, { nodeSkillFiles }] = await Promise.all([
    import("@modelcontextprotocol/server/ext/skills"),
    import("@modelcontextprotocol/server/ext/skills/node"),
  ]);
  return SkillsExtension.load(nodeSkillFiles(skillsDir), { strict: true });
}

/**
 * The math tools plus the bundled skills (SEP-2640 Skills extension: `skills/list`,
 * `skills/get`, `skill://` resources). Async because the skill catalog is read from disk.
 * Pass a catalog from {@link loadSkills} to reuse one across servers; one catalog may be
 * attached to any number of servers, but each server takes only one skills extension.
 */
export async function createServer(catalog?: SkillsCatalog): Promise<McpServer> {
  const server = buildServer();
  if (catalog === undefined && skillsDir === undefined) return server; // e.g. JSR over https: tools only
  (catalog ?? (await loadSkills())).attach(server);
  return server;
}
