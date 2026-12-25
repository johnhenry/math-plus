/**
 * Two levels of nesting (issue #174): a list or struct whose items or fields are lists or structs themselves.
 * Cells are plain arrays and objects at every level, with nulls at every level, and are checked against pyarrow in
 * both directions.
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import {
  type DataType,
  DateDay,
  Field,
  Int32,
  Int64,
  List,
  Struct,
  Table,
  TimestampMicrosecond,
  Utf8,

  vectorFromArray,
} from "apache-arrow";
import { col, fn, Frame, lit, UnsupportedTypeError } from "../src/index.ts";
import { describeField, dtypeLabel } from "../src/dtype.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };
const list = (type: DataType) => new List(new Field("item", type, true));
const struct = (fields: Record<string, DataType>) =>
  new Struct(Object.entries(fields).map(([name, type]) => new Field(name, type, true)));

const DAY = 19783;
const US = 1700000000123456n;
const TYPES: Record<string, DataType> = {
  ls: list(struct({ a: new Int32(), t: new TimestampMicrosecond(null), s: new Utf8() })),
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
const sample = (): Frame =>
  Frame.fromArrow(
    new Table({
      i: vectorFromArray([0, 1, 2, 3], new Int32()),
      ...Object.fromEntries(Object.entries(TYPES).map(([k, type]) => [k, buildVector(ROWS[k] as unknown[], type)])),
    } as never),
  );
const NAMES = Object.keys(TYPES);
const cells = (frame: Frame): Record<string, unknown[]> => Object.fromEntries(NAMES.map((c) => [c, frame.getSeries(c).toArray()]));

test("a list or struct inside a list or struct reads as plain arrays and objects", () => {
  const frame = sample();
  assert.deepEqual(cells(frame), ROWS);
  assert.deepEqual(frame.toRows()[0], { i: 0, ls: ROWS.ls?.[0], ll: ROWS.ll?.[0], sl: ROWS.sl?.[0], ss: ROWS.ss?.[0] });
  const inner = (frame.getSeries("ll").get(0) as unknown[])[0];
  assert.ok(Array.isArray(inner), "must be a plain Array, not a Vector");
});

test("the schema describes the inner type", () => {
  const [ls, ll, sl, ss] = NAMES.map((n) => sample().schema.find((f) => f.name === n));
  assert.deepEqual([ls?.dtype, ls?.itemDType, ls?.item?.dtype], ["list", "struct", "struct"]);
  assert.deepEqual(ls?.item?.structFields?.map((f) => f.dtype), ["int32", "timestamp_us", "utf8"]);
  assert.deepEqual([ll?.itemDType, ll?.item?.itemDType, ll?.item?.item?.dtype], ["list", "int64", "int64"]);
  assert.deepEqual(sl?.structFields?.map((f) => [f.dtype, f.itemDType]), [["list", "utf8"], ["list", "date32"]]);
  assert.equal(ss?.structFields?.[0]?.structFields?.[1]?.dtype, "date32");
  assert.deepEqual([ls, ll, ss].map((f) => dtypeLabel(f as never)), [
    "list<struct<a: int32, t: timestamp[us], s: utf8>>",
    "list<list<int64>>",
    "struct<p: struct<x: int32, d: date32>, n: int32>",
  ]);
  assert.equal(describeField(new Field("x", list(new Int32()), true)).item?.dtype, "int32");
});

test("a third level is refused and the error names the column", () => {
  const deep: DataType[] = [list(list(list(new Int32()))), struct({ a: list(struct({ b: new Int32() })) }), list(struct({ a: struct({ b: new Int32() }) }))];
  for (const type of deep) {
    assert.throws(() => describeField(new Field("deep", type, true)), (e: Error) => e instanceof UnsupportedTypeError && /column "deep"/.test(e.message));
  }
  const frame = Frame.fromArrow(new Table({ i: vectorFromArray([1], new Int32()), deep: vectorFromArray([[[[1]]]], deep[0] as never) } as never));
  assert.deepEqual(frame.select("i").toRows(), [{ i: 1 }]);
});

test("nested columns survive every operation that rebuilds or copies a column", () => {
  const frame = sample();
  const reversed = Object.fromEntries(NAMES.map((n) => [n, [...(ROWS[n] as unknown[])].reverse()]));
  const tail = Object.fromEntries(NAMES.map((n) => [n, (ROWS[n] as unknown[]).slice(1)]));
  assert.deepEqual(cells(frame.filter(col("i").gte(0)).collect()), ROWS);
  assert.deepEqual(cells(frame.sortBy({ column: "i", descending: true }).collect()), reversed);
  assert.deepEqual(cells(frame.join(frame.select("i"), { on: "i" }).collect()), ROWS);
  assert.deepEqual(cells(frame.slice(1, 4).collect()), tail);
  assert.deepEqual(cells(frame.slice(1, 4).filter(col("i").gte(0)).collect()), tail);
  const twice = Frame.fromIPC(frame.sortBy("i").concat(frame).toIPC());
  assert.deepEqual(cells(twice), Object.fromEntries(NAMES.map((n) => [n, [...(ROWS[n] as unknown[]), ...(ROWS[n] as unknown[])]])));
  assert.deepEqual(cells(frame.filter(col("i").gt(9)).collect()), { ls: [], ll: [], sl: [], ss: [] });
  assert.deepEqual(frame.getSeries("ls").fillNull([]).toArray()[1], []);
  assert.deepEqual(frame.getSeries("ls").unique().length, 4);
});

test("nested columns work as group and join keys, compared by value", () => {
  const frame = sample();
  for (const name of NAMES) {
    const doubled = Frame.fromArrow(frame.concat(frame.sortBy({ column: "i", descending: true })).toArrow());
    assert.equal(doubled.groupBy(name).aggregate({ n: fn.sum(col("i")) }).collect().length, 4, name);
    const right = frame.select(name).withColumns({ hit: lit(1) });
    // a null key matches nothing
    assert.equal(frame.join(right, { on: name }).collect().length, 3, name);
  }
});

test("toCSV() writes a nested cell as JSON", () => {
  assert.equal(sample().select("ll").toCSV(), 'll\n"[[""1"",null],null,[]]"\n\n[]\n"[[""4611686018427387905""],[""3"",""4""]]"\n');
});

const PY_TABLE = `
import datetime, json
import pyarrow as pa
D = lambda n: None if n is None else datetime.date(1970, 1, 1) + datetime.timedelta(days=n)
t = pa.table({
  "i": pa.array([0, 1, 2, 3], pa.int32()),
  "ls": pa.array([[{"a": 1, "t": ${US}, "s": "x"}, None, {"a": None, "t": None, "s": None}], None, [], [{"a": 2, "t": -1, "s": ""}]],
                 pa.list_(pa.struct([("a", pa.int32()), ("t", pa.timestamp("us")), ("s", pa.string())]))),
  "ll": pa.array([[[1, None], None, []], None, [], [[2**62 + 1], [3, 4]]], pa.list_(pa.list_(pa.int64()))),
  "sl": pa.array([{"tags": ["p", None], "days": [D(${DAY}), None]}, None, {"tags": None, "days": []}, {"tags": [], "days": None}],
                 pa.struct([("tags", pa.list_(pa.string())), ("days", pa.list_(pa.date32()))])),
  "ss": pa.array([{"p": {"x": 1, "d": D(${DAY})}, "n": 1}, None, {"p": None, "n": 2}, {"p": {"x": None, "d": None}, "n": None}],
                 pa.struct([("p", pa.struct([("x", pa.int32()), ("d", pa.date32())])), ("n", pa.int32())])),
})`;

test("pyarrow oracle: two levels of nesting in both directions over IPC", oracle, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-nesting-"));
  try {
    const [ours, theirs] = [join(dir, "ours.arrow"), join(dir, "theirs.arrow")];
    writeFileSync(ours, sample().toIPC());
    const same = runPyarrowJson(`${PY_TABLE}
with pa.OSFile(${JSON.stringify(theirs)}, "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
    for b in t.to_batches(max_chunksize=3): w.write_batch(b)
o = pa.ipc.open_file(${JSON.stringify(ours)}).read_all()
o.validate(full=True)
print(json.dumps([o[c].combine_chunks().equals(t[c].combine_chunks()) for c in t.column_names]))`);
    assert.deepEqual(same, [true, true, true, true, true]);
    const read = Frame.fromIPC(readFileSync(theirs));
    assert.deepEqual(cells(read), ROWS);
    assert.deepEqual(cells(read.sortBy("i").collect()), ROWS);
  } finally {
    rmSync(dir, { recursive: true });
  }
});
