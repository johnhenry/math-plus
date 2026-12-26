/**
 * Parquet MAP columns (issue #174): read as arrays of `[key, value]` pairs and written back as MAP. pyarrow is the
 * oracle in both directions.
 */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, DateDay, Field, Int32, Int64, List, Map_, Struct, Table, Utf8 } from "apache-arrow";
import { type ParquetQueryFilter, parquetSchema, type SchemaElement } from "hyparquet";
import { Frame, lit } from "@johnhenry/math-plus-frame-arrow";
import { mapTopLevelColumns, readParquet, scanParquetLazy, UnsupportedParquetTypeError, writeParquet } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };
const list = (type: DataType) => new List(new Field("item", type, true));
const map = (key: DataType, value: DataType): DataType =>
  new Map_(new Field("entries", new Struct([new Field("key", key, false), new Field("value", value, true)]), false) as never) as never;

const TYPES: Record<string, DataType> = {
  sm: map(new Utf8(), new Int32()),
  im: map(new Int64(), new Utf8()),
  dm: map(new DateDay(), list(new Int64())),
  pm: map(new Utf8(), new Struct([new Field("x", new Int32(), true)])),
  lm: list(map(new Utf8(), new Int32())),
  st: new Struct([new Field("m", map(new Int32(), new Int32()), true), new Field("n", new Int32(), true)]),
};
const ROWS: Record<string, [unknown, unknown, unknown, unknown]> = {
  sm: [[["b", 1], ["a", null], ["b", 3]], null, [], [["", 0]]], // a repeated key
  im: [[[2n ** 62n + 1n, "x"], [1n, null]], null, [], [[-1n, ""], [10n, "y"], [9n, "z"]]],
  dm: [[[19783, [1n, null]], [-1, null], [0, []]], null, [], [[1, [2n ** 62n + 1n]]]],
  pm: [[["p", { x: 1 }], ["q", null], ["r", { x: null }]], null, [], [["s", { x: 2 }]]],
  lm: [[[["k", 1]], null, []], null, [], [[["k", 2], ["l", null]]]],
  st: [{ m: [[2, 1], [1, 2]], n: 1 }, null, { m: null, n: 2 }, { m: [], n: null }],
};
const NAMES = Object.keys(TYPES);
const sample = (times = 1): Frame =>
  Frame.fromArrow(
    new Table(Object.fromEntries(NAMES.map((k) => [k, buildVector(Array.from({ length: times }, () => ROWS[k] as unknown[]).flat(), TYPES[k] as DataType)])) as never),
  );
const cells = (frame: Frame): Record<string, unknown[]> => Object.fromEntries(frame.columns.map((c) => [c, frame.getSeries(c).toArray()]));

async function withDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-map-"));
  try {
    await fn(dir);
  } finally {
    rmSync(dir, { recursive: true });
  }
}

test("a MAP column written by pyarrow reads as its pairs", async () => {
  const frame = await readParquet(new URL("fixtures/nested_map.parquet", import.meta.url).pathname);
  assert.equal(frame.schema.find((f) => f.name === "attrs")?.dtype, "map");
  const cell = frame.getSeries("attrs").toArray().find((c) => Array.isArray(c) && c.length > 0) as unknown[][];
  assert.ok(cell.every((pair) => Array.isArray(pair) && pair.length === 2));
});

test("maps round-trip with typed keys, stored order, repeated keys and nulls", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "m.parquet");
    await writeParquet(sample(), path);
    const read = await readParquet(path);
    assert.deepEqual(cells(read), ROWS);
    assert.deepEqual(read.schema.map((f) => f.dtype), ["map", "map", "map", "map", "list", "struct"]);
    assert.deepEqual(cells(await readParquet(path, { columns: ["im"] })), { im: ROWS.im });
    assert.deepEqual(cells(await (await scanParquetLazy(path)).select("lm").collectAsync()), { lm: ROWS.lm });
    await writeParquet(sample(500), path, { rowGroupSize: 300, compression: "zstd" });
    assert.deepEqual(cells(await readParquet(path)), cells(sample(500)));
    for (const rows of [[], [null], [null, null]]) {
      const frame = Frame.fromArrow(new Table(Object.fromEntries(NAMES.map((k) => [k, buildVector(rows, TYPES[k] as DataType)])) as never));
      await writeParquet(frame, path);
      assert.deepEqual(cells(await readParquet(path)), cells(frame));
    }
  });
});

test("filter: refused on a map column, unchanged on the other columns", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "f.parquet");
    await writeParquet(sample().withColumns({ i: lit(1) }), path);
    const filters: ParquetQueryFilter[] = [{ sm: { $ne: null } }, { $or: [{ i: { $eq: 2 } }, { $and: [{ "st.n": { $eq: 1 } }] }] }];
    for (const filter of filters) {
      await assert.rejects(readParquet(path, { filter }), /`filter` cannot be used on "(sm|st)", which holds a map; read the column and filter the result of `toRows\(\)` instead/);
    }
    assert.equal((await readParquet(path, { filter: { i: { $eq: 1 } } })).length, 4);
    // the same for a map that is only filtered on (issue #261)
    await assert.rejects(readParquet(path, { columns: ["i", "im"], filter: { sm: { $eq: { "": 0 } } } }), /`filter` cannot be used on "sm", which holds a map/);
  });
});

test("a MAP without the standard shape is refused by column name", () => {
  const refused = (elements: SchemaElement[]) =>
    assert.throws(
      () => mapTopLevelColumns(parquetSchema({ schema: [{ name: "root", num_children: 1 }, ...elements] } as never)),
      (e: Error) => e instanceof UnsupportedParquetTypeError && /column "m".*a MAP group/.test(e.message),
    );
  const outer: SchemaElement = { name: "m", converted_type: "MAP", repetition_type: "OPTIONAL", num_children: 1 };
  const leaf = (name: string): SchemaElement => ({ name, type: "INT32", repetition_type: "REQUIRED" });
  refused([outer, { name: "key_value", repetition_type: "REPEATED", num_children: 1 }, leaf("key")]); // no value
  refused([outer, { name: "key_value", repetition_type: "OPTIONAL", num_children: 2 }, leaf("key"), leaf("value")]);
  refused([outer, { name: "key_value", repetition_type: "REPEATED", num_children: 2 }, { name: "key", repetition_type: "REQUIRED", num_children: 1 }, leaf("x"), leaf("value")]);
  // JavaScript would list the value before the key
  refused([outer, { name: "key_value", repetition_type: "REPEATED", num_children: 2 }, leaf("key"), leaf("1")]);
  refused([outer, { name: "key_value", repetition_type: "REPEATED", num_children: 2 }, leaf("item"), leaf("item")]);
});

test("pyarrow oracle: maps in both directions", oracle, async () => {
  await withDir(async (dir) => {
    const [ours, theirs, many] = [join(dir, "ours.parquet"), join(dir, "theirs.parquet"), join(dir, "many.parquet")];
    await writeParquet(sample(), ours);
    await writeParquet(sample(700), many, { rowGroupSize: 999 });
    const same = runPyarrowJson(`
import datetime, json
import pyarrow as pa, pyarrow.parquet as pq
D = lambda n: datetime.date(1970, 1, 1) + datetime.timedelta(days=n)
i32 = pa.int32()
t = pa.table({
  "sm": pa.array([[("b", 1), ("a", None), ("b", 3)], None, [], [("", 0)]], pa.map_(pa.string(), i32)),
  "im": pa.array([[(2**62 + 1, "x"), (1, None)], None, [], [(-1, ""), (10, "y"), (9, "z")]], pa.map_(pa.int64(), pa.string())),
  "dm": pa.array([[(D(19783), [1, None]), (D(-1), None), (D(0), [])], None, [], [(D(1), [2**62 + 1])]], pa.map_(pa.date32(), pa.list_(pa.int64()))),
  "pm": pa.array([[("p", {"x": 1}), ("q", None), ("r", {"x": None})], None, [], [("s", {"x": 2})]], pa.map_(pa.string(), pa.struct([("x", i32)]))),
  "lm": pa.array([[[("k", 1)], None, []], None, [], [[("k", 2), ("l", None)]]], pa.list_(pa.map_(pa.string(), i32))),
  "st": pa.array([{"m": [(2, 1), (1, 2)], "n": 1}, None, {"m": None, "n": 2}, {"m": [], "n": None}], pa.struct([("m", pa.map_(i32, i32)), ("n", i32)])),
})
pq.write_table(t, ${JSON.stringify(theirs)}, row_group_size=3)
ref = pq.read_table(${JSON.stringify(theirs)}) # the types as pyarrow reads them from its own file
def same(path, want):
  got = pq.read_table(path)
  got.validate(full=True)
  return [got[c].type == ref[c].type and got[c].to_pylist() == want[c].to_pylist() for c in want.column_names]
print(json.dumps([same(${JSON.stringify(ours)}, t), same(${JSON.stringify(many)}, pa.concat_tables([t] * 700))]))
`);
    assert.deepEqual(same, [NAMES.map(() => true), NAMES.map(() => true)]);
    assert.deepEqual(cells(await readParquet(theirs)), ROWS);
  });
});
