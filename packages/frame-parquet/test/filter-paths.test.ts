/** The names in a `filter` are looked up in the file: a field that it does not have throws (issue #261), and a name can hold dots (issue #254). */
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, Int32, List, Map_, Struct, Table, Utf8, vectorFromArray } from "apache-arrow";
import type { AsyncBuffer, ParquetQueryFilter, SchemaElement } from "hyparquet";
import { ByteWriter, ParquetWriter } from "hyparquet-writer";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, readParquetFile, scanParquet, scanParquetLazy, writeParquet, writeParquetBuffer } from "../src/index.ts";

const int = new Int32();
const field = (name: string, type: Int32 | Struct = int): Field => new Field(name, type as Int32, true);

/** Four rows, `k` from 0 to 3. Every other column or field called `n...` holds `k` times its number. */
const frame = (columns: Record<string, unknown>): Frame => Frame.fromArrow(new Table({ k: vectorFromArray([0, 1, 2, 3], int), ...columns } as never));
const ints = (by: number) => vectorFromArray([0, 1, 2, 3].map((k) => k * by), int);

const DOTTED = () =>
  frame({
    "a.b": ints(10),
    a: ints(1),
    s: vectorFromArray([0, 1, 2, 3].map((k) => ({ x: k, "x.y": k * 100, in: { z: k } })), new Struct([field("x"), field("x.y"), field("in", new Struct([field("z")]))])),
    l: vectorFromArray([[1, 2], [3], [], [5]], new List(field("item"))),
  });

async function onEveryRoute(f: Frame, check: (rows: (filter: unknown, columns?: string[]) => Promise<unknown[]>) => Promise<void>): Promise<void> {
  const dir = await mkdtemp(join(tmpdir(), "frame-parquet-paths-"));
  try {
    const path = join(dir, "f.parquet");
    await writeParquet(f, path, { rowGroupSize: 2 });
    const routes: ((filter: ParquetQueryFilter, columns: string[]) => Promise<Frame>)[] = [
      (filter, columns) => readParquet(path, { filter, columns }),
      (filter, columns) => scanParquet(path, { filter, columns }),
      async (filter, columns) => (await scanParquetLazy(path, { filter, columns })).collectAsync(),
    ];
    for (const route of routes) await check(async (filter, columns = ["k"]) => (await route(filter as ParquetQueryFilter, columns)).getSeries("k").toArray());
  } finally {
    await rm(dir, { recursive: true });
  }
}

test("a struct field that the file does not have throws and names the ones it has", async () => {
  await onEveryRoute(DOTTED(), async (rows) => {
    for (const condition of [null, { $eq: 1 }, { $ne: null }, 1]) {
      for (const shape of [(f: unknown) => f, (f: unknown) => ({ $and: [{ k: { $gte: 0 } }, { $nor: [f] }] })]) {
        await assert.rejects(rows(shape({ "s.typo": condition })), /`filter`: "s" has no field "typo" \(available: x, x\.y, in\)/);
        await assert.rejects(rows(shape({ "s.in.typo": condition })), /`filter`: "s\.in" has no field "typo" \(available: z\)/);
        await assert.rejects(rows(shape({ "a.c": condition })), /`filter`: "a" has no field "c" \(it is not a struct\)/);
        await assert.rejects(rows(shape({ "l.item": condition })), /`filter`: "l" has no field "item" \(it is not a struct\)/);
        await assert.rejects(rows(shape({ "typo.x": condition })), /`filter`: no such column "typo" \(available: k, a\.b, a, s, l\)/);
      }
    }
    assert.deepEqual(await rows({ "s.in.z": { $gte: 2 } }), [2, 3]);
    assert.deepEqual(await rows({ "s.x": { $eq: 1 } }), [1]);
    assert.deepEqual(await rows({ "l.0": { $gte: 3 } }), [1, 3]);
  });
});

test("a key of a map is refused, whether the map is read or not", async () => {
  const entries = new Struct([new Field("key", new Utf8(), false), field("value")]);
  const map = new Map_(new Field("entries", entries, false) as never);
  const m = vectorFromArray([0, 1, 2, 3].map((i) => new Map([["color", i]])), map as never);
  const st = new Struct([new Field("m", map as never, true), field("x")]);
  const s = Frame.fromArrow(new Table({ s: vectorFromArray([0, 1, 2, 3].map((x) => ({ m: new Map([["color", x]]), x })), st as never) } as never));
  await onEveryRoute(frame({ m, st: s.toArrow().getChild("s") }), async (rows) => {
    for (const columns of [["k"], ["k", "m", "st"]]) {
      for (const key of ["m.color", "m", "st.m.color", "st.m", "m.key_value.key"]) {
        await assert.rejects(rows({ [key]: { $eq: 1 } }, columns), new RegExp(`cannot be used on column "${key.split(".")[0]}", which holds a map or a decimal; read it and filter the rows instead`), key);
      }
    }
    assert.deepEqual(await rows({ "st.x": { $gte: 2 } }), [2, 3]);
  });
});

test("a field of a repeated group without a LIST group throws, as a field of a list does", async () => {
  const writer = new ByteWriter();
  const [k, x]: SchemaElement[] = ["k", "x"].map((name) => ({ name, type: "INT32", repetition_type: "REQUIRED" }));
  const root = { name: "root", num_children: 2 };
  const list: SchemaElement[] = [{ name: "r", converted_type: "LIST", repetition_type: "REQUIRED", num_children: 1 }, { name: "list", repetition_type: "REPEATED", num_children: 1 }, { name: "element", repetition_type: "REQUIRED", num_children: 1 }];
  const file = new ParquetWriter({ writer, schema: [root, k as SchemaElement, ...list, x as SchemaElement] });
  file.write({ columnData: [{ name: "k", data: [0, 1, 2] }, { name: "r", data: [[{ x: 1 }], [], [{ x: 2 }, { x: 3 }]] }] });
  // the writer has no repeated groups without a LIST group, but the pages are the same: only the footer differs
  file.schema = [root, k as SchemaElement, { name: "r", repetition_type: "REPEATED", num_children: 1 }, x as SchemaElement];
  for (const group of file.row_groups) (group.columns[1]?.meta_data as { path_in_schema: string[] }).path_in_schema = ["r", "x"];
  file.finish();
  const bytes = writer.getBuffer();
  const buffer: AsyncBuffer = { byteLength: bytes.byteLength, slice: async (start, end) => bytes.slice(start, end) };
  const rows = async (filter: ParquetQueryFilter) => (await readParquetFile(buffer, { columns: ["k"], filter })).getSeries("k").toArray();
  await assert.rejects(rows({ "r.x": { $eq: 2 } }), /`filter`: "r" has no field "x" \(it is not a struct\)/);
  assert.deepEqual(await rows({ "r.0.x": { $eq: 2 } }), [2]);
});

test("a column or a field with a dot in its name can be used in a filter", async () => {
  await onEveryRoute(DOTTED(), async (rows) => {
    for (const columns of [["k"], ["k", "a.b", "s"]]) {
      assert.deepEqual(await rows({ "a.b": { $gte: 20 } }, columns), [2, 3]);
      assert.deepEqual(await rows({ "a.b": 10 }, columns), [1]);
      assert.deepEqual(await rows({ "s.x.y": { $gt: 100 } }, columns), [2, 3]);
      assert.deepEqual(await rows({ $or: [{ "a.b": { $eq: 0 } }, { $and: [{ "s.x.y": { $eq: 300 } }, { a: { $eq: 3 } }] }] }, columns), [0, 3]);
    }
  });
  const buffer = new Uint8Array(await writeParquetBuffer(DOTTED())).buffer;
  const file: AsyncBuffer = { byteLength: buffer.byteLength, slice: async (start, end) => buffer.slice(start, end) };
  const kept = await readParquetFile(file, { filter: { "a.b": { $gte: 20 }, "s.x.y": { $lt: 300 } } });
  assert.deepEqual(kept.toRows(), DOTTED().toRows().slice(2, 3)); // under their own names
});

test("a name that can be read in two ways is refused", async () => {
  const s = vectorFromArray([0, 1, 2, 3].map((b) => ({ b, c: b })), new Struct([field("b"), field("c")]));
  await onEveryRoute(frame({ "a.b": ints(10), a: s }), async (rows) => {
    await assert.rejects(rows({ "a.b": { $gte: 2 } }), /"a\.b" can mean "a" > "b" or "a\.b" in this file/);
    assert.deepEqual(await rows({ "a.c": { $gte: 2 } }), [2, 3]);
  });
});

test("a column called like a stand-in name keeps its own values", async () => {
  await onEveryRoute(frame({ "a.b": ints(10), dotted: ints(1), "c.d": ints(100), dotted_: ints(2) }), async (rows) => {
    assert.deepEqual(await rows({ "a.b": { $gte: 10 }, dotted: { $gte: 2 }, "c.d": { $lt: 300 }, dotted_: { $eq: 4 } }), [2]);
  });
});
