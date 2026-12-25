/** `columns` and `schema` list the columns in the order that `select` asked for, and `concat` pairs them by name (issue #217). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Int32, Table, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit } from "../src/index.ts";

const make = (from: number) =>
  Frame.fromArrow(new Table(Object.fromEntries(["a", "b", "c"].map((n, k) => [n, vectorFromArray([from + k, from + k + 10], new Int32())])) as never));
const frame = make(1);

test("columns, schema, rows and CSV have the selected order, also after other operations", () => {
  const selected = frame.select("c", "a");
  const plans: Record<string, [Frame, string[]]> = {
    select: [selected, ["c", "a"]],
    "select twice": [frame.select("c", "b", "a").select("a", "c"), ["a", "c"]],
    collect: [selected.collect(), ["c", "a"]],
    filter: [selected.filter(col("a").gt(0)), ["c", "a"]],
    sortBy: [selected.sortBy("a"), ["c", "a"]],
    limit: [selected.limit(1), ["c", "a"]],
    fillNull: [selected.fillNull(0), ["c", "a"]],
    withColumns: [selected.withColumns({ a: lit(1), z: col("c") }), ["c", "a", "z"]],
    rename: [selected.rename({ c: "q" }), ["q", "a"]],
    drop: [frame.select("c", "b", "a").drop("b"), ["c", "a"]],
    join: [selected.join(frame.select("b", "a"), { on: "a" }), ["c", "a", "b"]],
    concat: [selected.concat(make(5).select("a", "c")), ["c", "a"]],
  };
  for (const [name, [f, want]] of Object.entries(plans)) {
    assert.deepEqual(f.columns, want, name);
    assert.deepEqual(f.schema.map((s) => s.name), want, name);
    assert.deepEqual(Object.keys(f.toRows()[0] as object), want, name);
    assert.equal(f.toCSV().split("\n")[0], want.join(","), name);
  }
});

test("concat takes the same columns in any order, in the order of the first frame", () => {
  const [x, y] = [make(1).select("a", "c"), make(5).select("c", "a")];
  assert.deepEqual(x.concat(y).toRows(), [{ a: 1, c: 3 }, { a: 11, c: 13 }, { a: 5, c: 7 }, { a: 15, c: 17 }]);
  assert.deepEqual(y.concat(x).columns, ["c", "a"]);
  assert.deepEqual(y.concat(y.collect()).toRows().length, 4);
  assert.deepEqual(y.limit(0).concat(x).columns, ["c", "a"]);
  assert.deepEqual(Object.keys(y.limit(0).concat(x).toRows()[0] as object), ["c", "a"]); // the first frame has no rows
  assert.deepEqual(x.concat(y).groupBy("c").aggregate({ a: fn.sum(col("a")) }).toRows()[2], { c: 7, a: 5 });
  assert.throws(() => x.concat(make(1)).columns, /schema mismatch/);
  assert.throws(() => x.concat(make(1).select("a", "b")).columns, /schema mismatch/);
});
