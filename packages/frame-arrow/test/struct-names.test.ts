/** A struct cell is an object, which holds a field name only once, so a struct with two fields of one name is refused (issue #239). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Field, Int32, List, makeData, Map_, Struct, Table, Utf8, Vector, vectorFromArray } from "apache-arrow";
import { col, describeField, fn, Frame } from "../src/index.ts";

const twice = new Struct([new Field("x", new Int32(), true), new Field("x", new Int32(), true)]);
const ints = (values: number[]) => vectorFromArray(values, new Int32()).data[0];
const pair = new Vector([makeData({ type: twice, length: 2, nullCount: 0, children: [ints([1, 3]), ints([2, 4])] } as never)]);
const frame = Frame.fromArrow(new Table({ k: vectorFromArray([1, 2], new Int32()), s: pair }) as Table);
const error = /^Error: column "s" has a struct with more than one field called "x" \(fields: x, x\)\. .* leave it out with drop\(\) before filter, sortBy or join\.$/;

test("a struct with two fields of one name throws wherever its cells or its type are read", () => {
  const uses: (() => unknown)[] = [
    () => frame.toRows(),
    () => frame.toCSV(),
    () => frame.schema,
    () => frame.getSeries("s").toArray(),
    () => frame.sortBy("k").toRows(),
    () => frame.filter(col("k").gt(col("k"))).length,
    () => frame.groupBy("s").aggregate({ n: fn.count() }).length,
    () => frame.join(frame, { on: "k" }).length,
    () => frame.concat(frame).toRows(),
  ];
  for (const use of uses) assert.throws(use, error, String(use));
});

test("the other columns can be used, and the file can be written again as it is", () => {
  assert.deepEqual(frame.columns, ["k", "s"]);
  assert.deepEqual(frame.drop("s").toRows(), [{ k: 1 }, { k: 2 }]);
  assert.deepEqual(frame.filter(col("k").eq(col("k"))).select("k").toRows(), [{ k: 1 }, { k: 2 }]);
  const again = Frame.fromIPC(frame.toIPC()).toArrow().getChild("s") as Vector;
  assert.deepEqual([0, 1].map((i) => [...(again.getChildAt(i) as Vector)]), [[1, 3], [2, 4]]);
});

test("a struct at every level is checked", () => {
  const named = (type: DataType) => new Field("s", type, true);
  const entries = new Struct([new Field("key", new Utf8(), false), new Field("value", twice, true)]);
  for (const type of [twice, new List(new Field("item", twice, true)), new Struct([new Field("a", twice, true)]), new Map_(new Field("entries", entries, false) as never)]) {
    assert.throws(() => describeField(named(type as unknown as DataType)), error);
  }
  // the same name at two levels is no conflict
  const nested = new Struct([new Field("x", new Struct([new Field("x", new Int32(), true)]), true)]);
  assert.equal(describeField(named(nested)).dtype, "struct");
});
