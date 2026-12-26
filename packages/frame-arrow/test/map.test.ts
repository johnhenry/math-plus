/**
 * Map columns (issue #174): a cell is an array of `[key, value]` pairs in stored order, which keeps the key's type,
 * the order and repeated keys. Checked against pyarrow in both directions.
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, DateDay, Field, Int32, Int64, List, Map_, Struct, Table, Utf8, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit, UnsupportedTypeError } from "../src/index.ts";
import { describeField, dtypeLabel } from "../src/dtype.ts";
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
  lm: list(map(new Utf8(), new Int32())),
};
const ROWS: Record<string, unknown[]> = {
  sm: [[["b", 1], ["a", null], ["b", 3]], null, [], [["", 0]]], // a repeated key
  im: [[[2n ** 62n + 1n, "x"], [1n, null]], null, [], [[-1n, ""], [10n, "y"], [9n, "z"]]],
  dm: [[[19783, [1n, null]], [-1, null], [0, []]], null, [], [[1, [2n ** 62n + 1n]]]],
  lm: [[[["k", 1]], null, []], null, [], [[["k", 2], ["l", null]]]],
};
const NAMES = Object.keys(TYPES);
const sample = (): Frame =>
  Frame.fromArrow(
    new Table({
      i: vectorFromArray([0, 1, 2, 3], new Int32()),
      ...Object.fromEntries(NAMES.map((k) => [k, buildVector(ROWS[k] as unknown[], TYPES[k] as DataType)])),
    } as never),
  );
const cells = (frame: Frame): Record<string, unknown[]> => Object.fromEntries(NAMES.map((c) => [c, frame.getSeries(c).toArray()]));

test("a map cell reads as [key, value] pairs with typed keys, in order, repeated keys included", () => {
  const frame = sample();
  assert.deepEqual(cells(frame), ROWS);
  assert.deepEqual(frame.toRows()[3]?.im, [[-1n, ""], [10n, "y"], [9n, "z"]]);
  assert.deepEqual(new Map(frame.getSeries("im").get(3) as [bigint, string][]).get(10n), "y");
});

test("the schema describes the key and value types", () => {
  const fields = sample().schema.slice(1);
  assert.deepEqual(fields.map((f) => f.dtype), ["map", "map", "map", "list"]);
  assert.deepEqual([fields[2]?.mapKey?.dtype, fields[2]?.mapValue?.dtype, fields[2]?.mapValue?.item?.dtype], ["date32", "list", "int64"]);
  assert.deepEqual(fields.map(dtypeLabel), ["map<utf8, int32>", "map<int64, utf8>", "map<date32, list<int64>>", "list<map<utf8, int32>>"]);
});

test("a third level and a nested key are refused by column name", () => {
  for (const type of [map(new Utf8(), list(list(new Int32()))), list(map(new Utf8(), list(new Int32()))), map(list(new Int32()), new Int32())]) {
    assert.throws(() => describeField(new Field("deep", type, true)), (e: Error) => e instanceof UnsupportedTypeError && /column "deep"/.test(e.message));
  }
});

test("maps survive every operation that rebuilds or copies a column", () => {
  const frame = sample();
  const tail = Object.fromEntries(NAMES.map((n) => [n, (ROWS[n] as unknown[]).slice(1)]));
  assert.deepEqual(cells(frame.filter(col("i").gte(0))), ROWS);
  assert.deepEqual(cells(frame.sortBy({ column: "i", descending: true })), Object.fromEntries(NAMES.map((n) => [n, [...(ROWS[n] as unknown[])].reverse()])));
  assert.deepEqual(cells(frame.join(frame.select("i"), { on: "i" })), ROWS);
  assert.deepEqual(cells(frame.slice(1, 4)), tail);
  assert.deepEqual(cells(frame.slice(1, 4).filter(col("i").gte(0))), tail);
  const twice = Object.fromEntries(NAMES.map((n) => [n, [...(ROWS[n] as unknown[]), ...(ROWS[n] as unknown[])]]));
  assert.deepEqual(cells(Frame.fromIPC(frame.sortBy("i").concat(frame).toIPC())), twice);
  assert.deepEqual(frame.withColumns({ copy: col("im") }).getSeries("copy").toArray(), ROWS.im);
  assert.deepEqual(frame.filter(col("i").gt(9)).getSeries("sm").toArray(), []);
  assert.deepEqual(frame.getSeries("im").unique().length, 4);
  // a Map is accepted where a cell is given, a null key is not
  assert.deepEqual(frame.getSeries("sm").fillNull(new Map([["n", 7]])).toArray()[1], [["n", 7]]);
  assert.throws(() => frame.getSeries("sm").fillNull([[null, 1]]), /map key cannot be null/);
});

test("maps work as group and join keys, compared by their pairs in order", () => {
  const frame = sample();
  for (const name of NAMES) {
    assert.deepEqual(frame.concat(frame).groupBy(name).aggregate({ n: fn.count() }).getSeries("n").toArray(), [2n, 2n, 2n, 2n], name);
    assert.equal(frame.join(frame.select(name).withColumns({ hit: lit(1) }), { on: name }).collect().length, 3, name);
  }
  // a right-only key is converted to the left column's key and value types
  const left = Frame.fromArrow(new Table({ k: buildVector([[["a", 1n]]], map(new Utf8(), new Int64())) }));
  const right = Frame.fromArrow(new Table({ k: buildVector([[["a", 1]], [["b", 2]]], TYPES.sm as DataType), v: vectorFromArray([1, 2], new Int32()) }));
  assert.deepEqual(left.join(right, { on: "k", how: "right" }).toRows(), [{ k: [["a", 1n]], v: 1 }, { k: [["b", 2n]], v: 2 }]);
});

test("toCSV() writes a map cell as JSON pairs", () => {
  assert.equal(sample().select("im").slice(2, 4).toCSV(), 'im\n[]\n"[[""-1"",""""],[""10"",""y""],[""9"",""z""]]"\n');
});

test("pyarrow oracle: maps in both directions over IPC", oracle, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-map-"));
  try {
    const [ours, theirs] = [join(dir, "ours.arrow"), join(dir, "theirs.arrow")];
    writeFileSync(ours, sample().toIPC());
    const same = runPyarrowJson(`
import datetime, json
import pyarrow as pa
D = lambda n: datetime.date(1970, 1, 1) + datetime.timedelta(days=n)
t = pa.table({
  "i": pa.array([0, 1, 2, 3], pa.int32()),
  "sm": pa.array([[("b", 1), ("a", None), ("b", 3)], None, [], [("", 0)]], pa.map_(pa.string(), pa.int32())),
  "im": pa.array([[(2**62 + 1, "x"), (1, None)], None, [], [(-1, ""), (10, "y"), (9, "z")]], pa.map_(pa.int64(), pa.string())),
  "dm": pa.array([[(D(19783), [1, None]), (D(-1), None), (D(0), [])], None, [], [(D(1), [2**62 + 1])]], pa.map_(pa.date32(), pa.list_(pa.int64()))),
  "lm": pa.array([[[("k", 1)], None, []], None, [], [[("k", 2), ("l", None)]]], pa.list_(pa.map_(pa.string(), pa.int32()))),
})
with pa.OSFile(${JSON.stringify(theirs)}, "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
    for b in t.to_batches(max_chunksize=3): w.write_batch(b)
o = pa.ipc.open_file(${JSON.stringify(ours)}).read_all()
o.validate(full=True)
print(json.dumps([str(o[c].type) == str(t[c].type) and o[c].to_pylist() == t[c].to_pylist() for c in t.column_names]))`);
    assert.deepEqual(same, [true, true, true, true, true]);
    const read = Frame.fromIPC(readFileSync(theirs));
    assert.deepEqual(cells(read), ROWS);
    assert.deepEqual(cells(read.sortBy("i")), ROWS);
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test("a comparison on a map, list or struct column throws, on either side and without rows (issue #292)", () => {
  const point = new Struct([new Field("x", new Int32(), true)]);
  const frame = sample().withColumns({ one: lit(1) });
  const nested = Frame.fromArrow(new Table({ st: buildVector([{ x: 1 }, null], point), li: buildVector([[1], []], list(new Int32())) }));
  const cases: [Frame, string, string][] = [[frame, "sm", "map"], [frame, "lm", "list"], [nested, "st", "struct"], [nested, "li", "list"]];
  for (const [f, name, kind] of cases) {
    const message = new RegExp(`does not work on column "${name}", which holds a ${kind}; filter the result of toRows\\(\\)`);
    for (const op of ["eq", "ne", "lt", "lte", "gt", "gte"] as const) {
      assert.throws(() => f.filter(col(name)[op]("a")).toRows(), message, `${name} ${op}`);
      assert.throws(() => f.filter(lit(1)[op](col(name))).toRows(), message, `${name} ${op} on the right`);
    }
    assert.throws(() => f.limit(0).filter(col(name).eq("a")).toRows(), message);
    assert.throws(() => f.withColumns({ r: col(name).eq(col(name)) }).toRows(), message);
  }
  // what the message says to do, and a count of the cells that are there
  assert.deepEqual(frame.toRows().filter((row) => (row.sm as [string, number][] | null)?.some(([key]) => key === "a")).map((row) => row.i), [0]);
  assert.deepEqual(frame.groupBy("one").aggregate({ n: fn.count(col("sm")) }).getSeries("n").toArray(), [3n]);
});
