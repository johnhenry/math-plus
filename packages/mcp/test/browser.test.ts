/** The entry for the `browser` condition (issue #291): it bundles without a Node built-in, and its tools work. */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "esbuild";
import * as browser from "../src/browser.ts";
import * as index from "../src/index.ts";

/** The published entry in one file, as a page would load it. `--platform=browser` leaves a Node built-in unresolved, which is an error. */
async function bundle(): Promise<string> {
  const contents = `
    export * from "@johnhenry/math-plus-mcp";
    export { Client } from "@modelcontextprotocol/client";
    export { InMemoryTransport } from "@modelcontextprotocol/server";`;
  const resolveDir = dirname(fileURLToPath(import.meta.url));
  const define = { "import.meta.url": '"https://example.com/page.js"' }; // the test loads the bundle from a file
  const result = await build({ stdin: { contents, resolveDir }, bundle: true, write: false, format: "esm", platform: "browser", define, logLevel: "silent" });
  return result.outputFiles[0]?.text as string;
}

type Page = typeof browser & Pick<typeof import("@modelcontextprotocol/client"), "Client"> & Pick<typeof import("@modelcontextprotocol/server"), "InMemoryTransport">;

async function load(code: string): Promise<Page> {
  const dir = mkdtempSync(join(tmpdir(), "mcp-browser-"));
  try {
    writeFileSync(join(dir, "page.mjs"), code);
    return (await import(pathToFileURL(join(dir, "page.mjs")).href)) as Page;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test("the browser entry has the names of the main entry", () => {
  assert.deepEqual(Object.keys(browser).sort(), Object.keys(index).sort());
});

test("the package bundles for a browser, and the tools work there", async () => {
  const code = await bundle();
  assert.doesNotMatch(code, /ext\/skills\/node/);
  const page = await load(code);
  assert.equal(page.skillsDir, undefined);
  await assert.rejects(page.loadSkills(), /not available in a browser/);
  for (const server of [page.buildServer(), await page.createServer()]) {
    const [ours, theirs] = page.InMemoryTransport.createLinkedPair();
    await server.connect(theirs);
    const client = new page.Client({ name: "page", version: "0.0.0" });
    await client.connect(ours);
    assert.equal((await client.listTools()).tools.length, 16);
    const result = await client.callTool({ name: "symbolic_differentiate", arguments: { expression: "x^2" } });
    assert.equal((result.structuredContent as { text: string }).text, "2*x");
    await client.close();
  }
});
