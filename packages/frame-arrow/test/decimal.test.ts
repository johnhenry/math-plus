/**
 * decimal128 columns (issue #174): a cell is the exact decimal text with all of the column's fraction digits. Checked
 * against pyarrow in both directions, at 38 digits and below zero.
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Decimal, Field, Float64, Int32, List, Struct, Table, Utf8, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit, UnsupportedTypeError } from "../src/index.ts";
import { describeField, dtypeLabel } from "../src/dtype.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };
const dec = (precision: number, scale: number): DataType => new Decimal(scale, precision, 128);
const MAX = "9".repeat(38);

const TYPES: Record<string, DataType> = {
  price: dec(10, 2),
  big: dec(38, 0),
  tiny: dec(38, 38),
  list: new List(new Field("item", dec(5, 1), true)),
  row: new Struct([new Field("d", dec(20, 3), true)]),
};
const ROWS: Record<string, unknown[]> = {
  price: ["1.10", null, "-0.05", "10.00"],
  big: [MAX, null, `-${MAX}`, "0"],
  tiny: [`0.${"9".repeat(38)}`, null, `-0.${"0".repeat(37)}1`, `0.${"0".repeat(38)}`],
  list: [["1.5", null], null, [], ["-0.1"]],
  row: [{ d: "1.000" }, null, { d: null }, { d: "-12345678901234567.891" }],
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
const column = (values: unknown[], type: DataType): Frame => Frame.fromArrow(new Table({ d: buildVector(values, type) }));

test("a decimal cell reads as its exact text with every fraction digit", () => {
  const frame = sample();
  assert.deepEqual(cells(frame), ROWS);
  assert.equal(frame.getSeries("price").get(3), "10.00");
  assert.equal(frame.select("price").toCSV(), "price\n1.10\n\n-0.05\n10.00\n");
});

test("the schema carries precision and scale, and other decimals are refused", () => {
  const [, price] = sample().schema;
  assert.deepEqual([price?.dtype, price?.precision, price?.scale, dtypeLabel(price as never)], ["decimal128", 10, 2, "decimal128(10, 2)"]);
  for (const type of [new Decimal(2, 50, 256), new Decimal(-2, 10, 128)]) {
    assert.throws(() => describeField(new Field("d", type, true)), UnsupportedTypeError);
  }
});

test("decimals survive every operation that rebuilds or copies a column, and sort by value", () => {
  const frame = sample();
  const tail = Object.fromEntries(NAMES.map((n) => [n, (ROWS[n] as unknown[]).slice(1)]));
  assert.deepEqual(cells(frame.filter(col("i").gte(0))), ROWS);
  assert.deepEqual(cells(frame.join(frame.select("i"), { on: "i" })), ROWS);
  assert.deepEqual(cells(frame.slice(1, 4)), tail);
  assert.deepEqual(cells(frame.slice(1, 4).filter(col("i").gte(0))), tail);
  assert.deepEqual(cells(Frame.fromIPC(frame.sortBy("i").toIPC())), ROWS);
  assert.deepEqual(frame.withColumns({ copy: col("price") }).getSeries("copy").toArray(), ROWS.price);
  assert.deepEqual(frame.sortBy("price").getSeries("price").toArray(), ["-0.05", "1.10", "10.00", null]);
  assert.deepEqual(frame.sortBy({ column: "big", descending: true }).getSeries("big").toArray(), [MAX, "0", `-${MAX}`, null]);
  assert.deepEqual(frame.concat(frame).getSeries("price").unique().toArray(), ROWS.price);
});

test("building a decimal column takes text, integers and numbers, and refuses what does not fit", () => {
  assert.deepEqual(column(["1", "+2.5", 3n, 0.1, 1e-2, "4.000"], dec(5, 2)).getSeries("d").toArray(), ["1.00", "2.50", "3.00", "0.10", "0.01", "4.00"]);
  assert.throws(() => column(["1.005"], dec(5, 2)), /1\.005 does not fit in decimal128\(5, 2\)/);
  assert.throws(() => column(["1000"], dec(5, 2)), /1000 does not fit/);
  for (const bad of ["abc", "", "1,5", NaN, true]) assert.throws(() => column([bad], dec(5, 2)), /must be a decimal text/);
});

test("comparisons are by value, not by text, and exact", () => {
  const frame = column(["9.00", "10.00", "-1.00", null], dec(10, 2));
  const kept = (predicate: Parameters<Frame["filter"]>[0]) => frame.filter(predicate).getSeries("d").toArray();
  assert.deepEqual(kept(col("d").gt(9)), ["10.00"]);
  assert.deepEqual(kept(col("d").gt("9")), ["10.00"]);
  assert.deepEqual(kept(col("d").eq("10.0")), ["10.00"]);
  assert.deepEqual(kept(col("d").ne(10n)), ["9.00", "-1.00"]);
  assert.deepEqual(kept(lit(0).lt(col("d"))), ["9.00", "10.00"]);
  assert.deepEqual(kept(col("d").lt(Infinity)), ["9.00", "10.00", "-1.00"]);
  assert.deepEqual(kept(col("d").eq(NaN)), []);
  assert.throws(() => kept(col("d").eq("ten")), /cannot compare a decimal128 value with "ten"/);
  assert.deepEqual(column(["0.1"], dec(5, 1)).filter(col("d").eq(0.1)).collect().length, 1);
  assert.deepEqual(column([MAX], dec(38, 0)).filter(col("d").gt(`${MAX.slice(0, -1)}8`)).collect().length, 1);
  const two = Frame.fromArrow(new Table({ a: buildVector(["1.5"], dec(5, 1)), b: buildVector(["1.50"], dec(9, 2)) }));
  assert.equal(two.filter(col("a").eq(col("b"))).collect().length, 1);
});

test("arithmetic, sums, math functions, casts and tensors refuse a decimal column; counting works", async () => {
  const frame = column(["1.10", null], dec(10, 2));
  assert.deepEqual(frame.groupBy("d").aggregate({ n: fn.count(col("d")) }).toRows(), [{ d: "1.10", n: 1n }, { d: null, n: 0n }]);
  for (const expr of [col("d").add(1), fn.sum(col("d")).overAll(), fn.mean(col("d")).overAll(), fn.stddev(col("d")).overAll(), fn.sqrt(col("d")), fn.month(col("d"))]) {
    assert.throws(() => frame.withColumns({ x: expr }).toRows(), /numeric operand|decimal128/);
  }
  // also when there is no value to refuse
  const empty = column([null], dec(10, 2));
  for (const agg of [fn.sum(col("d")), fn.mean(col("d")), fn.stddev(col("d"))]) {
    assert.throws(() => empty.groupBy("d").aggregate({ x: agg }).toRows(), /decimal128/);
    assert.throws(() => empty.withColumns({ x: agg.overAll() }).toRows(), /decimal128/);
  }
  assert.throws(() => frame.getSeries("d").cast("float64"), /unsupported cast/);
  await assert.rejects(frame.getSeries("d").toTensor(), /cannot represent|decimal128/);
});

test("decimals work as group and join keys, compared by value across types", () => {
  const right = (values: unknown[], type: DataType): Frame =>
    Frame.fromArrow(new Table({ d: buildVector(values, type), v: vectorFromArray(values.map((_, i) => i), new Int32()) } as never));
  const left = column(["1.50", "2.00", null], dec(10, 2));
  const matched = (r: Frame) => left.join(r, { on: "d" }).toRows();
  const both = [{ d: "1.50", v: 0 }, { d: "2.00", v: 1 }];
  assert.deepEqual(matched(right(["1.5", "2", null], dec(38, 1))), both);
  assert.deepEqual(matched(right([1.5, 2, null], new Float64())), both);
  assert.deepEqual(matched(right([1, 2, null], new Int32())), [both[1]]);
  assert.deepEqual(matched(right(["1.50"], new Utf8())), []);
  assert.deepEqual(left.concat(left).groupBy("d").aggregate({ n: fn.count() }).getSeries("n").toArray(), [2n, 2n, 2n]);
  // a right-only key becomes a cell of the left type, or throws
  const outer = (l: Frame, r: Frame) => l.join(r, { on: "d", how: "right" }).getSeries("d").toArray();
  assert.deepEqual(outer(left, right(["7.5"], dec(38, 1))), ["7.50"]);
  assert.deepEqual(outer(left, right([3], new Int32())), ["3.00"]);
  assert.deepEqual(outer(column([1], new Int32()), right(["3.00"], dec(10, 2))), [3]);
  assert.deepEqual(outer(column([1], new Float64()), right(["3.10"], dec(10, 2))), [3.1]);
  assert.throws(() => outer(left, right(["0.125"], dec(10, 3))), /cannot be stored as decimal128\(10, 2\)/);
  assert.throws(() => outer(column([1], new Int32()), right(["3.10"], dec(10, 2))), /cannot be stored as int32/);
});

test("pyarrow oracle: decimals in both directions over IPC", oracle, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-decimal-"));
  try {
    const [ours, theirs] = [join(dir, "ours.arrow"), join(dir, "theirs.arrow")];
    writeFileSync(ours, sample().toIPC());
    const same = runPyarrowJson(`
import json
from decimal import Decimal as D
import pyarrow as pa
d = pa.decimal128
t = pa.table({
  "i": pa.array([0, 1, 2, 3], pa.int32()),
  "price": pa.array([D("1.10"), None, D("-0.05"), D("10.00")], d(10, 2)),
  "big": pa.array([D("${MAX}"), None, D("-${MAX}"), D(0)], d(38, 0)),
  "tiny": pa.array([D("${ROWS.tiny?.[0]}"), None, D("${ROWS.tiny?.[2]}"), D(0)], d(38, 38)),
  "list": pa.array([[D("1.5"), None], None, [], [D("-0.1")]], pa.list_(d(5, 1))),
  "row": pa.array([{"d": D("1.000")}, None, {"d": None}, {"d": D("-12345678901234567.891")}], pa.struct([("d", d(20, 3))])),
})
with pa.OSFile(${JSON.stringify(theirs)}, "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
    for b in t.to_batches(max_chunksize=3): w.write_batch(b)
o = pa.ipc.open_file(${JSON.stringify(ours)}).read_all()
o.validate(full=True)
print(json.dumps([o[c].combine_chunks().equals(t[c].combine_chunks()) for c in t.column_names]))`);
    assert.deepEqual(same, [true, true, true, true, true, true]);
    const read = Frame.fromIPC(readFileSync(theirs));
    assert.deepEqual(cells(read), ROWS);
    assert.deepEqual(cells(read.sortBy("i")), ROWS);
  } finally {
    rmSync(dir, { recursive: true });
  }
});
