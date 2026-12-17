/**
 * `registerMathTools(server)`: the supported way to mount the nine math tools on a caller-owned
 * `McpServer`. Checked against the same baseline fixture that guards `buildServer()` / `createServer()`.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Client } from "@modelcontextprotocol/client";
import { InMemoryTransport, McpServer } from "@modelcontextprotocol/server";
import { buildServer, registerMathTools } from "../src/index.ts";

const baseline = JSON.parse(readFileSync(new URL("./fixtures/baseline.json", import.meta.url), "utf8")) as {
  tools: Array<{ name: string; description?: string; inputSchema: any }>;
  results: Array<{ name: string; arguments: Record<string, unknown>; result: { content: Array<{ type: string; text: string }>; isError?: boolean } }>;
};

async function connect(server: McpServer): Promise<Client> {
  const [ct, st] = InMemoryTransport.createLinkedPair();
  await server.connect(st);
  const client = new Client({ name: "test-client", version: "0.0.0" });
  await client.connect(ct);
  return client;
}

test("registers the 9 tools on a foreign server, identical to buildServer()", async () => {
  const foreign = new McpServer({ name: "someone-else", version: "9.9.9" });
  assert.equal(registerMathTools(foreign), undefined);
  const mine = await connect(foreign);
  const ref = await connect(buildServer());
  const a = [...(await mine.listTools()).tools].sort((x, y) => x.name.localeCompare(y.name));
  const b = [...(await ref.listTools()).tools].sort((x, y) => x.name.localeCompare(y.name));
  assert.deepEqual(a.map((t) => t.name), baseline.tools.map((t) => t.name));
  assert.equal(a.length, 9);
  assert.deepEqual(a, b); // names, descriptions and schemas byte-identical to what buildServer() serves
  for (const [i, t] of a.entries()) {
    const base = baseline.tools[i]!;
    assert.equal(t.description, base.description);
    // Independent of buildServer() (which delegates to registerMathTools): the baseline's property set and required list.
    assert.deepEqual(Object.keys(t.inputSchema.properties ?? {}).sort(), Object.keys(base.inputSchema.properties ?? {}).sort(), `${t.name} properties`);
    assert.deepEqual([...(t.inputSchema.required ?? [])].sort(), [...(base.inputSchema.required ?? [])].sort(), `${t.name} required`);
  }
  await mine.close();
  await ref.close();
});

test("tool results match the baseline fixture", async () => {
  const foreign = new McpServer({ name: "someone-else", version: "9.9.9" });
  registerMathTools(foreign);
  const client = await connect(foreign);
  for (const b of baseline.results) {
    const r = (await client.callTool({ name: b.name, arguments: b.arguments })) as typeof b.result;
    assert.equal(Boolean(r.isError), Boolean(b.result.isError), b.name);
    if (!/^MCP error -32602/.test(b.result.content[0]?.text ?? "")) assert.deepEqual(r.content, b.result.content, b.name);
  }
  await client.close();
});

test("adds no skills capability and leaves the server identity alone", async () => {
  const foreign = new McpServer({ name: "someone-else", version: "9.9.9" });
  registerMathTools(foreign);
  const client = await connect(foreign);
  assert.equal(client.getServerVersion()?.name, "someone-else");
  assert.equal(client.getServerVersion()?.version, "9.9.9");
  const caps = JSON.stringify(client.getServerCapabilities() ?? {});
  assert.ok(!/skill/i.test(caps), `unexpected skills capability: ${caps}`);
  await client.close();
});

test("a second call on the same server throws (SDK duplicate-name error), not a silent double registration", () => {
  const foreign = new McpServer({ name: "someone-else", version: "9.9.9" });
  registerMathTools(foreign);
  assert.throws(() => registerMathTools(foreign), /already registered/i);
});
