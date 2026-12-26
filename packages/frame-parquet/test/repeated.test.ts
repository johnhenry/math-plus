/** A column that is REPEATED itself, without a LIST group, is a list of required elements (issue #271). */
import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import type { AsyncBuffer, SchemaElement } from "hyparquet";
import { ByteWriter, ParquetWriter } from "hyparquet-writer";
import { readParquet, readParquetFile, scanParquet, scanParquetLazy, UnsupportedParquetTypeError, writeParquetBuffer } from "../src/index.ts";

const root = (n: number): SchemaElement => ({ name: "root", num_children: n });
const k: SchemaElement = { name: "k", type: "INT32", repetition_type: "REQUIRED" };

/**
 * A file with the columns `k` (the row number) and `r`. hyparquet-writer cannot write a repeated column, but the pages of
 * a required list of required elements are the same, so only the footer is changed. `element` has the names and types,
 * the element itself first; `leaves` the paths of its columns.
 */
function repeated(rows: unknown[][], element: SchemaElement[], leaves: string[][] = [["r"]], annotation: Partial<SchemaElement> = {}, statistics = true): Uint8Array {
  const [first, ...rest] = element as [SchemaElement, ...SchemaElement[]];
  const bytes = new ByteWriter();
  const list: SchemaElement[] = [{ name: "r", converted_type: "LIST", repetition_type: "REQUIRED", num_children: 1 }, { name: "list", repetition_type: "REPEATED", num_children: 1 }];
  const writer = new ParquetWriter({ writer: bytes, schema: [root(2), k, ...list, { ...first, name: "element", repetition_type: "REQUIRED" }, ...rest], statistics });
  writer.write({ columnData: [{ name: "k", data: rows.map((_, i) => i) }, { name: "r", data: rows, columnIndex: statistics }], rowGroupSize: 3 });
  writer.schema = [root(2), k, { ...first, ...annotation, name: "r", repetition_type: "REPEATED" }, ...rest];
  for (const group of writer.row_groups) {
    leaves.forEach((path, i) => {
      (group.columns[i + 1]?.meta_data as { path_in_schema: string[] }).path_in_schema = path;
    });
  }
  writer.finish();
  return bytes.getBytes();
}

const bufferOf = (bytes: Uint8Array): AsyncBuffer => ({ byteLength: bytes.length, slice: async (start, end) => new Uint8Array(bytes.subarray(start, end)).buffer });
const cells = (frame: { toRows(): Record<string, unknown>[] }) => frame.toRows().map((row) => row.r);

const INTS = [[1], [], [2, 3], [4, 5, 6], [], [7]];

test("a repeated number is a list, on every route", async () => {
  const bytes = repeated(INTS, [{ name: "r", type: "INT32" }]);
  const dir = await mkdtemp(join(tmpdir(), "frame-parquet-repeated-"));
  try {
    const path = join(dir, "r.parquet");
    await writeFile(path, bytes);
    for (const frame of [await readParquetFile(bufferOf(bytes)), await readParquet(path), await scanParquet(path), await (await scanParquetLazy(path)).collectAsync()]) {
      assert.deepEqual(frame.schema.map((c) => c.dtype), ["int32", "list"]);
      assert.deepEqual(cells(frame), INTS);
    }
    assert.deepEqual(cells(await readParquet(path, { filter: { k: { $gte: 3 } } })), INTS.slice(3));
    assert.deepEqual(cells(await readParquet(path, { columns: ["r"] })), INTS);
  } finally {
    await rm(dir, { recursive: true });
  }
});

test("repeated text, 64-bit integers and decimals", async () => {
  const text = [["a", ""], [], ["b"], ["\u00e9"]];
  assert.deepEqual(cells(await readParquetFile(bufferOf(repeated(text, [{ name: "r", type: "BYTE_ARRAY", converted_type: "UTF8" }])))), text);
  const big = [[1n], [], [2n, 9007199254740993n]];
  assert.deepEqual(cells(await readParquetFile(bufferOf(repeated(big, [{ name: "r", type: "INT64" }])))), big);
  const decimals = await readParquetFile(bufferOf(repeated([[150, 1], []], [{ name: "r", type: "INT32" }], [["r"]], { converted_type: "DECIMAL", precision: 5, scale: 2 })));
  assert.equal(String(decimals.schema[1]?.arrowType.children[0]?.type), "Decimal[5e+2]");
  assert.deepEqual((cells(decimals) as unknown[][]).map((c) => c.map(String)), [["1.50", "0.01"], []]);
});

test("a repeated group is a list of structs", async () => {
  const rows = [[{ x: 1, y: "a" }, { x: 2, y: null }], [], [{ x: 3, y: "c" }], [{ x: 4, y: null }]];
  const group: SchemaElement[] = [{ name: "r", num_children: 2 }, { name: "x", type: "INT32", repetition_type: "REQUIRED" }, { name: "y", type: "BYTE_ARRAY", converted_type: "UTF8", repetition_type: "OPTIONAL" }];
  const frame = await readParquetFile(bufferOf(repeated(rows, group, [["r", "x"], ["r", "y"]])));
  assert.deepEqual(cells(frame), rows);
  const one = await readParquetFile(bufferOf(repeated([[{ x: 1 }], [], [{ x: 2 }, { x: 3 }]], [{ name: "r", num_children: 1 }, group[1] as SchemaElement], [["r", "x"]])));
  assert.deepEqual(cells(one), [[{ x: 1 }], [], [{ x: 2 }, { x: 3 }]]);
});

test("written again, it is a usual list", async () => {
  const frame = await readParquetFile(bufferOf(repeated(INTS, [{ name: "r", type: "INT32" }])));
  assert.deepEqual(cells(await readParquetFile(bufferOf(await writeParquetBuffer(frame)))), INTS);
});

test("a repeated LIST group throws", async () => {
  const bytes = repeated([[{ x: 1 }]], [{ name: "r", num_children: 1 }, { name: "x", type: "INT32", repetition_type: "REQUIRED" }], [["r", "x"]], { converted_type: "LIST" });
  await assert.rejects(readParquetFile(bufferOf(bytes)), (error) => error instanceof UnsupportedParquetTypeError && /"r".*repeated itself/.test(error.message));
  assert.deepEqual((await readParquetFile(bufferOf(bytes), { columns: ["k"] })).columns, ["k"]);
});

test("a filter on the column itself finds the rows that a scan of everything finds (issue #278)", async () => {
  const text = [["a"], [], ["b", "c"], ["d"], ["a", "e"], ["f"], [], []];
  const cases: [unknown[][], SchemaElement, unknown[]][] = [
    [[...INTS, [], []], { name: "r", type: "INT32" }, [0, 3, 9, [], [1], [2, 3]]],
    [text, { name: "r", type: "BYTE_ARRAY", converted_type: "UTF8" }, ["", "b", "z", [], ["a"], ["b", "c"]]],
  ];
  for (const [rows, element, values] of cases) {
    const [skipping, scanning] = [true, false].map((statistics) => bufferOf(repeated(rows, [element], [["r"]], {}, statistics)));
    const conditions = values.flatMap((v) => [v, { $in: [v] }, { $nin: [v] }, ...["$eq", "$ne", "$gt", "$gte", "$lt", "$lte"].map((op) => ({ [op]: v }))]);
    for (const r of [null, { $ne: null }, ...conditions]) {
      const [got, want] = await Promise.all([skipping, scanning].map((file) => readParquetFile(file as AsyncBuffer, { filter: { r } as never })));
      assert.deepEqual(got?.toRows(), want?.toRows(), JSON.stringify(r));
    }
    const empty = await readParquetFile(skipping as AsyncBuffer, { filter: { r: { $eq: [] } } as never });
    assert.deepEqual(empty.getSeries("k").toArray(), rows.flatMap((row, i) => (row.length === 0 ? [i] : [])));
  }
});
