/**
 * Two levels of nesting (issue #174): list<struct>, list<list>, struct<list> and struct<struct>, with nulls at every
 * level. pyarrow is the oracle in both directions.
 */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, DateDay, Field, Int32, Int64, List, Struct, Table, TimestampMicrosecond, Utf8 } from "apache-arrow";
import { parquetSchema, type SchemaElement } from "hyparquet";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { mapTopLevelColumns, readParquet, scanParquetLazy, UnsupportedParquetTypeError, writeParquet } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };
const list = (type: DataType) => new List(new Field("item", type, true));
const struct = (fields: Record<string, DataType>) =>
  new Struct(Object.entries(fields).map(([name, type]) => new Field(name, type, true)));

const DAY = 19783;
const US = 1700000000123456n;
const TYPES: Record<string, DataType> = {
  ls: list(struct({ a: new Int32(), t: new TimestampMicrosecond("UTC"), s: new Utf8() })),
  ll: list(list(new Int64())),
  sl: struct({ tags: list(new Utf8()), days: list(new DateDay()) }),
  ss: struct({ p: struct({ x: new Int32(), d: new DateDay() }), n: new Int32() }),
};
const ROWS: Record<string, unknown[]> = {
  ls: [[{ a: 1, t: US, s: "x" }, null, { a: null, t: null, s: null }], null, [], [{ a: 2, t: -1n, s: "" }]],
  ll: [[[1n, null], null, []], null, [], [[2n ** 62n + 1n], [3n, 4n]]],
  sl: [{ tags: ["p", null], days: [DAY, null] }, null, { tags: null, days: [] }, { tags: [], days: null }],
  ss: [{ p: { x: 1, d: DAY }, n: 1 }, null, { p: null, n: 2 }, { p: { x: null, d: null }, n: null }],
};
const NAMES = Object.keys(TYPES);
/** The sample rows, `times` times over. */
const sample = (times = 1): Frame =>
  Frame.fromArrow(
    new Table(Object.fromEntries(NAMES.map((k) => [k, buildVector(Array.from({ length: times }, () => ROWS[k] as unknown[]).flat(), TYPES[k] as DataType)])) as never),
  );
const cells = (frame: Frame): Record<string, unknown[]> => Object.fromEntries(frame.columns.map((c) => [c, frame.getSeries(c).toArray()]));

async function withDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-nesting-"));
  try {
    await fn(dir);
  } finally {
    rmSync(dir, { recursive: true });
  }
}

test("two levels of nesting round-trip with nulls at every level", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "n.parquet");
    await writeParquet(sample(), path);
    const read = await readParquet(path);
    assert.deepEqual(cells(read), ROWS);
    assert.deepEqual(read.schema[0]?.item?.structFields?.map((f) => f.dtype), ["int32", "timestamp_us", "utf8"]);
    assert.deepEqual(cells(await readParquet(path, { columns: ["sl"] })), { sl: ROWS.sl });
    assert.deepEqual(cells(await (await scanParquetLazy(path)).collectAsync()), ROWS);
    // several row groups, and a second write of what was read
    await writeParquet(sample(500), path, { rowGroupSize: 300, compression: "zstd" });
    const many = await readParquet(path);
    assert.deepEqual(cells(many), cells(sample(500)));
    await writeParquet(many, path);
    assert.deepEqual(cells(await readParquet(path)), cells(many));
  });
});

test("a column whose rows are all null or all empty round-trips", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "e.parquet");
    for (const rows of [[null, null], [], [null]]) {
      const frame = Frame.fromArrow(new Table(Object.fromEntries(NAMES.map((k) => [k, buildVector(rows, TYPES[k] as DataType)])) as never));
      await writeParquet(frame, path);
      assert.deepEqual(cells(await readParquet(path)), cells(frame));
    }
    const empty = Frame.fromArrow(new Table({ ls: buildVector([[], []], TYPES.ls as DataType), ll: buildVector([[], [[]]], TYPES.ll as DataType) } as never));
    await writeParquet(empty, path);
    assert.deepEqual(cells(await readParquet(path)), { ls: [[], []], ll: [[], [[]]] });
  });
});

const schemaOf = (elements: SchemaElement[]) =>
  parquetSchema({ version: 1, schema: elements, num_rows: 0n, row_groups: [], metadata_length: 0 } as never);

test("a third level, and a repeated field outside a LIST, are refused by column name", () => {
  const listOf = (name: string, rest: SchemaElement[]): SchemaElement[] => [
    { name, converted_type: "LIST", repetition_type: "OPTIONAL", num_children: 1 },
    { name: "list", repetition_type: "REPEATED", num_children: 1 },
    ...rest,
  ];
  const leaf: SchemaElement = { name: "element", type: "INT32", repetition_type: "OPTIONAL" };
  const refused = (elements: SchemaElement[], message: RegExp) =>
    assert.throws(
      () => mapTopLevelColumns(schemaOf([{ name: "root", num_children: 1 }, ...elements])),
      (e: Error) => e instanceof UnsupportedParquetTypeError && message.test(e.message),
    );
  refused(listOf("deep", listOf("element", listOf("element", [leaf]))), /column "deep".*more than 2 levels deep/);
  refused(
    [
      { name: "s", repetition_type: "OPTIONAL", num_children: 1 },
      { name: "r", repetition_type: "REPEATED", num_children: 1 },
      { name: "x", type: "INT32", repetition_type: "OPTIONAL" },
    ],
    /column "s".*repeated field "r"/,
  );
});

test("pyarrow oracle: two levels of nesting in both directions", oracle, async () => {
  await withDir(async (dir) => {
    const [ours, theirs, many] = [join(dir, "ours.parquet"), join(dir, "theirs.parquet"), join(dir, "many.parquet")];
    await writeParquet(sample(), ours);
    await writeParquet(sample(700), many, { rowGroupSize: 999, compression: "zstd" });
    const same = runPyarrowJson(`
import datetime, json
import pyarrow as pa, pyarrow.parquet as pq
D = lambda n: None if n is None else datetime.date(1970, 1, 1) + datetime.timedelta(days=n)
t = pa.table({
  "ls": pa.array([[{"a": 1, "t": ${US}, "s": "x"}, None, {"a": None, "t": None, "s": None}], None, [], [{"a": 2, "t": -1, "s": ""}]],
                 pa.list_(pa.struct([("a", pa.int32()), ("t", pa.timestamp("us", tz="UTC")), ("s", pa.string())]))),
  "ll": pa.array([[[1, None], None, []], None, [], [[2**62 + 1], [3, 4]]], pa.list_(pa.list_(pa.int64()))),
  "sl": pa.array([{"tags": ["p", None], "days": [D(${DAY}), None]}, None, {"tags": None, "days": []}, {"tags": [], "days": None}],
                 pa.struct([("tags", pa.list_(pa.string())), ("days", pa.list_(pa.date32()))])),
  "ss": pa.array([{"p": {"x": 1, "d": D(${DAY})}, "n": 1}, None, {"p": None, "n": 2}, {"p": {"x": None, "d": None}, "n": None}],
                 pa.struct([("p", pa.struct([("x", pa.int32()), ("d", pa.date32())])), ("n", pa.int32())])),
})
pq.write_table(t, ${JSON.stringify(theirs)}, row_group_size=3)
def same(path, want):
  got = pq.read_table(path)
  got.validate(full=True)
  return [str(got[c].type).replace("item:", "element:") == str(want[c].type).replace("item:", "element:") and got[c].to_pylist() == want[c].to_pylist() for c in want.column_names]
print(json.dumps([same(${JSON.stringify(ours)}, t), same(${JSON.stringify(many)}, pa.concat_tables([t] * 700))]))
`);
    assert.deepEqual(same, [[true, true, true, true], [true, true, true, true]]);
    assert.deepEqual(cells(await readParquet(theirs)), ROWS);
  });
});
