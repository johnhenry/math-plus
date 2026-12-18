/**
 * Wire-level tests for the v2 migration and the Skills extension (SEP-2640).
 *
 * - tools/list and tools/call match a baseline fixture captured from the
 *   pre-v2 (SDK 1.x) server, for 2025-era (legacy) and 2026-07-28 clients.
 * - skills/list returns the expected skills with manifests whose digests match
 *   the bytes on disk; skills/get and resources/read agree with the files.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Client } from "@modelcontextprotocol/client";
import { SkillsClient } from "@modelcontextprotocol/client/ext/skills";
import { InMemoryTransport } from "@modelcontextprotocol/server";
import { buildServer, createServer, skillsDir as maybeSkillsDir } from "../src/server.ts";
import { calls } from "./fixtures/calls.ts";
import { assertMatchesBaseline } from "./fixtures/compare.ts";

const baseline = JSON.parse(readFileSync(new URL("./fixtures/baseline.json", import.meta.url), "utf8")) as {
  tools: Array<{ name: string; description?: string; inputSchema: any }>;
  results: Array<{ name: string; arguments: Record<string, unknown>; result: { content: Array<{ type: string; text: string }>; isError?: boolean } }>;
};

if (maybeSkillsDir === undefined) throw new Error("tests run from a file: URL, so skillsDir must be set");
const skillsDir: string = maybeSkillsDir;

const EXPECTED_SKILLS = ["math-plus-mcp", "math-plus-numeric", "math-plus-symbolic"];

async function connect(server: Awaited<ReturnType<typeof createServer>> | ReturnType<typeof buildServer>, modern: boolean): Promise<Client> {
  const [ct, st] = InMemoryTransport.createLinkedPair();
  await server.connect(st);
  const client = new Client(
    { name: "test-client", version: "0.0.0" },
    modern ? { versionNegotiation: { mode: "auto" } } : undefined,
  );
  await client.connect(ct);
  return client;
}

/** Schema shape that matters to a caller: property names, types and the required set. */
function shape(schema: any): unknown {
  const props: Record<string, unknown> = {};
  for (const [k, v] of Object.entries<any>(schema.properties ?? {})) props[k] = normalizeProp(v);
  return { type: schema.type, props, required: [...(schema.required ?? [])].sort() };
}
function normalizeProp(v: any): unknown {
  // Zod 4 adds `propertyNames: {type:"string"}` to string-keyed records (implied by JSON object keys) and
  // `$schema` / `additionalProperties:false` on objects; none changes what a caller may send.
  const { $schema, additionalProperties, propertyNames, ...rest } = v;
  void $schema;
  void propertyNames;
  // Zod 4 spells `.int()` as the safe-integer range; the same set of values to a caller.
  if (rest.type === "integer") {
    if (rest.maximum === Number.MAX_SAFE_INTEGER) delete rest.maximum;
    if (rest.minimum === Number.MIN_SAFE_INTEGER) delete rest.minimum;
  }
  if (rest.items) rest.items = normalizeProp(rest.items);
  if (rest.properties) rest.properties = Object.fromEntries(Object.entries<any>(rest.properties).map(([k, x]) => [k, normalizeProp(x)]));
  if (rest.additionalProperties && typeof rest.additionalProperties === "object") rest.additionalProperties = normalizeProp(rest.additionalProperties);
  if (Array.isArray(rest.required)) rest.required = [...rest.required].sort();
  return rest;
}

test("every SKILL.md has exactly one frontmatter block (a stale second block once shipped a wrong description)", () => {
  for (const n of EXPECTED_SKILLS) {
    const lines = readFileSync(join(skillsDir, n, "SKILL.md"), "utf8").split("\n");
    assert.equal(lines[0], "---", `${n}: starts with frontmatter`);
    const close = lines.indexOf("---", 1);
    assert.ok(close > 0, `${n}: frontmatter is closed`);
    assert.deepEqual(lines.slice(1, close).map((l) => l.split(":")[0]), ["name", "description"], `${n}: frontmatter keys`);
    const body = lines.slice(close + 1);
    assert.equal(body.filter((l) => l === "---").length, 0, `${n}: no stray --- in the body`);
    assert.equal(body.filter((l) => /^(name|description):/.test(l)).length, 0, `${n}: no stray name:/description: lines in the body`);
  }
});

for (const modern of [false, true]) {
  const label = modern ? "2026-07-28 client" : "2025-era client";

  test(`tools/list matches the pre-v2 baseline for the original nine tools (${label})`, async () => {
    const client = await connect(await createServer(), modern);
    const { tools } = await client.listTools();
    const sorted = [...tools].sort((a, b) => a.name.localeCompare(b.name)).filter((t) => baseline.tools.some((x) => x.name === t.name));
    assert.deepEqual(sorted.map((t) => t.name), baseline.tools.map((t) => t.name)); // the original nine are all still served
    for (const [i, t] of sorted.entries()) {
      const b = baseline.tools[i]!;
      assert.equal(t.description, b.description, `${t.name} description`);
      assert.deepEqual(shape(t.inputSchema), shape(b.inputSchema), `${t.name} input schema`);
    }
    await client.close();
  });

  test(`tools/call results are identical to the pre-v2 baseline (${label})`, async () => {
    const client = await connect(await createServer(), modern);
    for (const b of baseline.results) {
      const r = (await client.callTool({ name: b.name, arguments: b.arguments })) as typeof b.result;
      const label2 = `${b.name} ${JSON.stringify(b.arguments)}`;
      assert.equal(Boolean(r.isError), Boolean(b.result.isError), `${label2}: isError`);
      const protocolValidation = /^MCP error -32602/.test(b.result.content[0]?.text ?? "");
      if (protocolValidation) {
        // Argument-validation wording belongs to the SDK; only the failure itself is part of the contract.
        assert.equal(r.isError, true, label2);
      } else {
        assertMatchesBaseline(b.name, r.content, b.result.content, Boolean(b.result.isError), label2);
      }
    }
    await client.close();
  });
}

// ---- skills --------------------------------------------------------------------

function files(e: { resources: unknown }): Array<{ uri: string; size: number; digest: string }> {
  assert.ok(Array.isArray(e.resources), "bundled skills publish an explicit file manifest");
  return e.resources as Array<{ uri: string; size: number; digest: string }>;
}

function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? walk(p) : [p];
  });
}

test("skills ship next to the module and the package files list includes them", () => {
  const here = dirname(fileURLToPath(import.meta.url));
  assert.equal(skillsDir, join(here, "..", "skills"));
  const pkg = JSON.parse(readFileSync(join(here, "..", "package.json"), "utf8"));
  assert.ok(pkg.files.includes("skills"), "package.json files must include skills");
  for (const n of EXPECTED_SKILLS) {
    const md = readFileSync(join(skillsDir, n, "SKILL.md"), "utf8");
    assert.ok(md.split("\n").length <= 200, `${n}/SKILL.md should stay under ~200 lines`);
  }
});

for (const modern of [false, true]) {
  const label = modern ? "2026-07-28 client" : "2025-era client";

  test(`skills/list returns the expected skills with manifests matching disk bytes (${label})`, async () => {
    const client = await connect(await createServer(), modern);
    const skills = new SkillsClient(client);
    assert.equal(skills.supported, true);
    const { skills: entries } = await skills.list();
    assert.deepEqual(entries.map((e) => String(e.frontmatter.name)).sort(), EXPECTED_SKILLS);
    for (const e of entries) {
      const name = String(e.frontmatter.name);
      assert.ok(String(e.frontmatter.description).length > 20, `${name} description`);
      assert.equal(e.uri, `skill://${name}/SKILL.md`);
      const prefix = `skill://${name}/`;
      for (const r of files(e)) {
        assert.ok(r.uri.startsWith(prefix), r.uri);
        const bytes = readFileSync(join(skillsDir, name, r.uri.slice(prefix.length)));
        assert.equal(r.size, bytes.length, `${r.uri} size`);
        assert.equal(r.digest, `sha256:${sha256(bytes)}`, `${r.uri} digest`);
      }
      // every file on disk is in the manifest, and nothing else is
      const onDisk = walk(join(skillsDir, name)).map((p) => relative(join(skillsDir, name), p).split("\\").join("/")).sort();
      assert.deepEqual(files(e).map((r) => r.uri.slice(prefix.length)).sort(), onDisk);
    }
    await client.close();
  });

  test(`skills/get and resources/read serve files identical to disk (${label})`, async () => {
    const client = await connect(await createServer(), modern);
    const skills = new SkillsClient(client);
    const { skills: entries } = await skills.list();
    for (const e of entries) {
      const name = String(e.frontmatter.name);
      const prefix = `skill://${name}/`;
      const { skill } = await skills.get(e.uri);
      assert.deepEqual(skill, e);
      for (const r of files(e)) {
        const rel = r.uri.slice(prefix.length);
        const file = await skills.read(e, rel); // verifies size + digest against the entry
        assert.deepEqual(Buffer.from(file.bytes), readFileSync(join(skillsDir, name, rel)));
        assert.equal(file.verified, true);
        // and straight through resources/read, not just the helper
        const res = await client.readResource({ uri: r.uri });
        const text = (res.contents[0] as { text?: string }).text;
        assert.equal(text, readFileSync(join(skillsDir, name, rel), "utf8"));
      }
    }
    await client.close();
  });
}

test("plain buildServer() keeps the old synchronous shape: tools only, no skills capability", async () => {
  const client = await connect(buildServer(), false);
  const { tools } = await client.listTools();
  assert.equal(tools.length, 16);
  assert.equal(new SkillsClient(client).supported, false);
  await client.close();
});

test("each createServer() call yields an independent server instance", async () => {
  const [a, b] = [await createServer(), await createServer()];
  assert.notEqual(a, b);
  const [ca, cb] = [await connect(a, false), await connect(b, false)];
  assert.equal((await new SkillsClient(ca).list()).skills.length, EXPECTED_SKILLS.length);
  assert.equal((await new SkillsClient(cb).list()).skills.length, EXPECTED_SKILLS.length);
  await ca.close();
  await cb.close();
});
