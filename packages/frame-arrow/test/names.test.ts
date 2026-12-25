/** No step of a plan loses a column because of its name: two columns with one name, and unknown names, throw (issues #230, #231). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, Int32, makeData, RecordBatch, Schema, Struct, Table, tableToIPC, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit } from "../src/index.ts";

const make = (columns: Record<string, (number | null)[]>) =>
  Frame.fromArrow(new Table(Object.fromEntries(Object.entries(columns).map(([k, v]) => [k, vectorFromArray(v, new Int32())]))));
let reads = 0;
const lazy = (f: Frame) =>
  Frame.fromLazySource(f.toArrow().schema, async (wanted) => {
    reads++;
    return f.toArrow().select(f.columns.filter((n) => wanted === "all" || wanted.has(n)));
  });
const x = make({ k: [1], a: [1], b: [2] });
const y = make({ k: [1], a: [3] });
const z = make({ k: [1], a: [4], a_right: [5] });

/** The plan throws `error` for every use, eager and lazy, also when nothing uses the column. A lazy one reads nothing. */
async function refused(plan: (x: Frame, y: Frame, z: Frame) => Frame, error: RegExp, used?: string) {
  const frame = plan(x, y, z);
  for (const use of [() => frame.columns, () => frame.schema, () => frame.toRows(), () => frame.toCSV(), () => frame.toIPC(), () => frame.length, () => frame.limit(1).concat(frame).toRows()]) {
    assert.throws(use, error, `${plan}: ${use}`);
  }
  if (used) assert.throws(() => frame.select(used).toRows(), error);
  reads = 0;
  await assert.rejects(plan(lazy(x), lazy(y), lazy(z)).collectAsync(), error, String(plan));
  assert.equal(reads, 0);
}

test("two columns with one name are refused (issue #230)", async () => {
  await refused((x, y) => x.join(y, { on: "k" }).join(y, { on: "k" }), /join: the result would have two columns called "a_right"\. .*suffix: "_right2"/, "b");
  await refused((x, _, z) => x.join(z, { on: "k" }), /two columns called "a_right"/, "b");
  await refused((_, y, z) => z.join(y, { on: "k", how: "outer" }), /two columns called "a_right"/, "k");
  await refused((x, y) => x.join(y, { on: "k", suffix: "" }), /two columns called "a"\. .*suffix: "_right2"/, "b");
  await refused((x) => x.rename({ a: "b" }), /rename: the columns "a" and "b" would both be called "b"/, "b");
  await refused((x) => x.rename({ a: "q", b: "q" }), /the columns "a" and "b" would both be called "q"/, "k");
  await refused((x) => x.groupBy("k").aggregate({ k: fn.sum(col("a")) }), /"k" is a key and also the name of an aggregate/);

  const schema = new Schema([new Field("a", new Int32(), true), new Field("a", new Int32(), true)]);
  const children = [[1], [2]].map((v) => vectorFromArray(v, new Int32()).data[0]);
  const table = new Table(schema, [new RecordBatch(schema, makeData({ type: new Struct(schema.fields), length: 1, nullCount: 0, children } as never) as never)]);
  const error = /more than one column is called "a" \(columns: a, a\)/;
  assert.throws(() => Frame.fromArrow(table), error);
  assert.throws(() => Frame.fromIPC(tableToIPC(table, "file")), error);
  assert.throws(() => Frame.fromLazySource(schema, async () => table), error);
  assert.deepEqual(Frame.fromArrow(table.selectAt([1])).toRows(), [{ a: 2 }]); // as the error advises
  assert.throws(() => Frame.fromCSV("a,b,a\n1,2,3\n"), /Frame\.fromCSV: more than one column is called "a"/);
});

test("the suffix that the error of join suggests works, and no value is lost", () => {
  assert.deepEqual(x.join(y, { on: "k" }).join(z.drop("a_right"), { on: "k", suffix: "_right2" }).toRows(), [{ k: 1, a: 1, b: 2, a_right: 3, a_right2: 4 }]);
  const taken = make({ k: [1], a: [1], a_right: [2], a_right2: [3] });
  assert.throws(() => taken.join(y, { on: "k" }).columns, /suffix: "_right3"/);
  assert.deepEqual(taken.join(y, { on: "k", suffix: "_right3" }).toRows(), [{ k: 1, a: 1, a_right: 2, a_right2: 3, a_right3: 3 }]);
});

test("an unknown column is refused, with the columns that exist (issue #231)", async () => {
  const error = (step: string) => new RegExp(`${step}: no such column "zz" \\(available: k, a, b\\)`);
  await refused((x) => x.select("a", "zz"), error("select"), "a");
  await refused((x) => x.drop("zz"), error("drop"), "a");
  await refused((x) => x.rename({ zz: "b" }), error("rename"), "b");
  await refused((x) => x.sortBy("a", { column: "zz", descending: true }), error("sortBy"), "a");
  await refused((x) => x.dropNull("zz"), error("dropNull"), "a");
  await refused((x) => x.groupBy("zz").aggregate({ n: fn.count() }), error("groupBy"), "n");
  await refused((x, y) => x.join(y, { on: "zz" }), /join: no such column "zz" on the left frame \(available: k, a, b\)/, "a");
  await refused((x, y) => x.join(y, { on: ["k", "b"] }), /join: no such column "b" on the right frame \(available: k, a\)/, "a");
  await refused((x) => x.rename({ a: "c" }).select("a"), /select: no such column "a" \(available: k, c, b\)/);
  await refused((x) => x.select("a").withColumns({ c: lit(1) }).sortBy("b"), /sortBy: no such column "b" \(available: a, c\)/);
});

test("names that are fine keep working", async () => {
  const cases: [(x: Frame, y: Frame) => Frame, Record<string, unknown>[]][] = [
    [(x) => x.rename({ a: "b", b: "a" }), [{ k: 1, b: 1, a: 2 }]],
    [(x) => x.rename({ a: "a" }).select("a"), [{ a: 1 }]],
    [(x) => x.drop("b").rename({ a: "b" }), [{ k: 1, b: 1 }]],
    [(x) => x.select("a", "a"), [{ a: 1 }]],
    [(x) => x.drop("a", "a"), [{ k: 1, b: 2 }]],
    [(x) => x.groupBy("k", "k").aggregate({ n: fn.count() }), [{ k: 1, n: 1n }]],
    [(x) => x.withColumns({ a: lit(9), c: col("a") }).select("c", "a"), [{ c: 1, a: 9 }]],
    [(x, y) => x.join(y, { on: "k" }).select("a_right", "a"), [{ a_right: 3, a: 1 }]],
    [(x) => x.join(x, { on: ["k", "a", "b"] }), [{ k: 1, a: 1, b: 2 }]],
  ];
  for (const [plan, rows] of cases) {
    assert.deepEqual(plan(x, y).toRows(), rows, String(plan));
    assert.deepEqual(plan(x, y).columns, Object.keys(rows[0] as object), String(plan));
    assert.deepEqual(plan(x, y).toArrow().schema.names, plan(x, y).columns, String(plan));
    assert.deepEqual((await plan(lazy(x), lazy(y)).collectAsync()).toRows(), rows, String(plan));
  }
  // names that every JavaScript object has
  const frame = make({ toString: [null], constructor: [2] });
  assert.deepEqual(frame.rename({ constructor: "c" }).toRows(), [{ toString: null, c: 2 }] as never);
  assert.deepEqual(frame.fillNull({ constructor: 0 }).getSeries("toString").toArray(), [null]);
});
