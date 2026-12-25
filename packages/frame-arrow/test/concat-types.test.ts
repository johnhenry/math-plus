import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import {
  type DataType, DateDay, Decimal, Dictionary, Field, Float32, Float64, Int, Int16, Int32, Int64, Int8, List, Map_, Struct, Table,
  TimestampMicrosecond, TimestampMillisecond, TimestampNanosecond, Uint32, Uint64, Utf8, vectorFromArray, Bool,
} from "apache-arrow";
import { col, fn, Frame, lit } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";

const list = (item: DataType, name = "item") => new List(new Field(name, item, true));
const struct = (fields: Record<string, DataType>) => new Struct(Object.entries(fields).map(([k, t]) => new Field(k, t, true)));
const map = (key: DataType, value: DataType, names = ["key", "value"]) =>
  new Map_(new Field("entries", new Struct([new Field(names[0] as string, key, false), new Field(names[1] as string, value, true)]), false) as never) as unknown as DataType;

/** Every type a frame can hold, with one cell; no two of them may be concatenated. */
const TYPES: [string, DataType, unknown][] = [
  ["bool", new Bool(), true],
  ["int8", new Int8(), 1],
  ["int16", new Int16(), 1],
  ["int32", new Int32(), 1],
  ["uint32", new Uint32(), 1],
  ["int64", new Int64(), 1n],
  ["uint64", new Uint64(), 1n],
  ["float32", new Float32(), 1.5],
  ["float64", new Float64(), 1.5],
  ["utf8", new Utf8(), "a"],
  ["dictionary", new Dictionary(new Utf8(), new Int32()), "a"],
  ["dictionary, int8 index", new Dictionary(new Utf8(), new Int8()), "a"],
  ["date32", new DateDay(), 1],
  ["timestamp_ms", new TimestampMillisecond(null), 1n],
  ["timestamp_us", new TimestampMicrosecond(null), 1n],
  ["timestamp_ns", new TimestampNanosecond(null), 1n],
  ["timestamp_us, UTC", new TimestampMicrosecond("UTC"), 1n],
  ["timestamp_us, Oslo", new TimestampMicrosecond("Europe/Oslo"), 1n],
  ["decimal(5, 2)", new Decimal(2, 5, 128), "1.10"],
  ["decimal(6, 2)", new Decimal(2, 6, 128), "1.10"],
  ["decimal(5, 1)", new Decimal(1, 5, 128), "1.1"],
  ["list<int32>", list(new Int32()), [1]],
  ["list<float64>", list(new Float64()), [1.5]],
  ["list<timestamp_us>", list(new TimestampMicrosecond(null)), [1n]],
  ["list<timestamp_us, UTC>", list(new TimestampMicrosecond("UTC")), [1n]],
  ["list<decimal(5, 2)>", list(new Decimal(2, 5, 128)), ["1.10"]],
  ["list<decimal(5, 1)>", list(new Decimal(1, 5, 128)), ["1.1"]],
  ["list<list<int32>>", list(list(new Int32())), [[1]]],
  ["list<list<int64>>", list(list(new Int64())), [[1n]]],
  ["struct<x, y>", struct({ x: new Int32(), y: new Int32() }), { x: 1, y: 2 }],
  ["struct<y, x>", struct({ y: new Int32(), x: new Int32() }), { x: 1, y: 2 }],
  ["struct<x>", struct({ x: new Int32() }), { x: 1 }],
  ["struct<x: float64, y>", struct({ x: new Float64(), y: new Int32() }), { x: 1.5, y: 2 }],
  ["map<utf8, int32>", map(new Utf8(), new Int32()), [["a", 1]]],
  ["map<utf8, float64>", map(new Utf8(), new Float64()), [["a", 1.5]]],
  ["map<int32, int32>", map(new Int32(), new Int32()), [[1, 1]]],
];
const frameOf = (type: DataType, cells: unknown[], id = 1) =>
  Frame.fromArrow(new Table({ id: buildVector(cells.map(() => id), new Int32()), v: buildVector(cells, type) }));
const lazy = (f: Frame) =>
  Frame.fromLazySource(f.toArrow().schema, async (wanted) => f.toArrow().select(f.columns.filter((n) => wanted === "all" || wanted.has(n))));

test("concat of columns with different types throws wherever the rows are used (issue #209)", async () => {
  for (const [a, typeA, cellA] of TYPES) {
    for (const [b, typeB, cellB] of TYPES) {
      const [left, right] = [frameOf(typeA, [cellA]), frameOf(typeB, [cellB])];
      if (a === b) {
        assert.deepEqual(left.concat(right).toRows(), [...left.toRows(), ...right.toRows()], a);
        continue;
      }
      const error = (e: Error) => /column "v" is (.+) in frame 0 and (.+) in frame 1\. /.test(e.message) && RegExp.$1 !== RegExp.$2;
      for (const both of [left.concat(right), left.slice(0, 0).concat(right), left.concat(right.filter(lit(false))), left.slice(0, 0).concat(right.slice(0, 0))]) {
        for (const use of [() => both.schema, () => both.columns, () => both.toRows(), () => both.toCSV(), () => both.toIPC(), () => both.length, () => both.select("id").toRows()]) {
          assert.throws(use, error, `${a} with ${b}: ${use}`);
        }
      }
      await assert.rejects(lazy(left).concat(lazy(right)).collectAsync(), error, `${a} with ${b}, lazy`);
      await assert.rejects(lazy(left).concat(right).select("id").collectAsync(), error, `${a} with ${b}, lazy, not used`);
    }
  }
});

test("concat of frames with different column names throws wherever the rows are used", async () => {
  const one = Frame.fromArrow(new Table({ a: vectorFromArray([1], new Int32()), b: vectorFromArray([2], new Int32()) }));
  const other = one.withColumns({ a: lit(3), c: lit(4) }).drop("b");
  for (const both of [one.concat(other), one.concat(one.drop("b")), one.drop("b").concat(one), one.concat(one, other.limit(0))]) {
    for (const use of [() => both.toRows(), () => both.toCSV(), () => both.toIPC(), () => both.select("a").toRows(), () => both.groupBy("a").aggregate({ n: fn.count() }).toRows()]) {
      assert.throws(use, /schema mismatch — frame 0 has columns \[.*\], frame \d has \[.*\]\. Use rename\(\)/);
    }
    await assert.rejects(both.collectAsync(), /schema mismatch/);
  }
});

test("the same type from another source is the same type", () => {
  for (const [name, type, cell] of TYPES) {
    const frame = frameOf(type, [cell, null]);
    const read = Frame.fromIPC(frame.toIPC());
    const rows = [...frame.toRows(), ...frame.toRows()];
    assert.deepEqual(frame.concat(read).toRows(), rows, name);
    assert.deepEqual(read.concat(frame).toRows(), rows, name);
    assert.deepEqual(read.concat(read.filter(lit(true)).sortBy("id")).toRows(), rows, name);
    assert.equal(read.limit(0).concat(frame.limit(0)).length, 0);
  }
  const generic = Frame.fromArrow(new Table({ v: vectorFromArray([1], new Int(true, 32) as never) }));
  const int32 = Frame.fromArrow(new Table({ v: vectorFromArray([2], new Int32()) }));
  assert.equal(generic.concat(int32).length + int32.concat(generic).length, 4);
  // names that differ between writers
  const [a, b] = [frameOf(list(new Int32()), [[1]]), frameOf(list(new Int32(), "element"), [[2]])];
  assert.deepEqual(Frame.fromIPC(a.concat(b).toIPC()).getSeries("v").toArray(), [[1], [2]]);
  const [c, d] = [frameOf(map(new Utf8(), new Int32()), [[["a", 1]]]), frameOf(map(new Utf8(), new Int32(), ["keys", "values"]), [[["b", 2]]])];
  assert.deepEqual(Frame.fromIPC(c.concat(d).toIPC()).getSeries("v").toArray(), [[["a", 1]], [["b", 2]]]);
});

test("the error of concat tells how to convert the column, and that works", () => {
  const cases: [DataType, unknown, DataType, unknown, string, unknown[]][] = [
    [new Int32(), 3, new Float64(), 1.5, "float64", [3, 1.5]],
    [new Int32(), 3, new Int64(), 5n, "int64", [3n, 5n]],
    [new Dictionary(new Utf8(), new Int8()), "x", new Utf8(), "y", "utf8", ["x", "y"]],
  ];
  for (const [typeA, a, typeB, b, target, want] of cases) {
    const frames = [frameOf(typeA, [a]), frameOf(typeB, [b])];
    assert.throws(() => Frame.concat(frames).toRows(), new RegExp(`Convert it where it is not ${target}: .*assign\\(new Table\\(\\{ "v": .*cast\\("${target}"\\)`));
    const converted = frames.map((frame) => Frame.fromArrow(frame.toArrow().assign(new Table({ v: frame.getSeries("v").cast(target as never).toVector() }))));
    assert.deepEqual(Frame.concat(converted).getSeries("v").toArray(), want);
  }
  assert.throws(() => frameOf(new Int32(), [1]).concat(frameOf(new Utf8(), ["a"])).toRows(), /cast\(\) does not convert between these types/);
  const three = frameOf(new Int32(), [1]);
  assert.throws(() => Frame.concat([three, three, frameOf(new Int32(), [1]).withColumns({ id: lit("a"), v: col("v").add(lit(1)) })]).toRows(), /column "id" is int32 in frame 0 and utf8 in frame 2; column "v" is int32 in frame 0 and float64 in frame 2/);
});

test("a lazy source that returns another type than it announced is refused", async () => {
  const [int, float] = [frameOf(new Int32(), [1]), frameOf(new Float64(), [1.5])];
  const lying = Frame.fromLazySource(int.toArrow().schema, async () => float.toArrow());
  await assert.rejects(int.concat(lying).collectAsync(), /column "v" is int32 in frame 0 and float64 in frame 1/);
  await assert.rejects(int.concat(lying).select("v").collectAsync(), /column "v" is int32 in frame 0 and float64 in frame 1/);
});
