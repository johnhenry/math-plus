/** A text with a byte order mark is the same after writeParquet and readParquet (issue #270). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, List, Table, Utf8, vectorFromArray } from "apache-arrow";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquetFile, writeParquetBuffer } from "../src/index.ts";

test("writeParquet and readParquet keep a byte order mark", async () => {
  const s = ["\ufeffid", "id", null, "\ufeff\ufeffid", "i\ufeffd"];
  const l = [["\ufeffid", null], [], null, ["id"], ["\ufeff"]];
  const frame = Frame.fromArrow(new Table({ s: vectorFromArray(s, new Utf8()), l: vectorFromArray(l, new List(new Field("item", new Utf8(), true)) as never) } as never));
  const bytes = await writeParquetBuffer(frame);
  const file = { byteLength: bytes.length, slice: async (start: number, end?: number) => new Uint8Array(bytes.subarray(start, end)).buffer };
  assert.deepEqual((await readParquetFile(file)).toRows(), s.map((text, i) => ({ s: text, l: l[i] })));
});
