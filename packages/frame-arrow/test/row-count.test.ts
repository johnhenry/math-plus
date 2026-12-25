/** A frame keeps its rows when the columns that are used need none of its own columns (issue #215). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Int32, Table, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit } from "../src/index.ts";

const frame = Frame.fromArrow(new Table({ a: vectorFromArray([1, 2, null], new Int32()) }));

const STEPS: Record<string, [Frame, number]> = {
  nothing: [frame, 3],
  rename: [frame.rename({ a: "b" }), 3],
  withColumns: [frame.withColumns({ x: lit(1) }), 3],
  fillNull: [frame.fillNull(0), 3],
  dropNull: [frame.dropNull(), 2],
  filter: [frame.filter(lit(true)), 3],
  "filter by a column": [frame.filter(col("a").gt(1)), 1],
  "filter nothing": [frame.filter(lit(false)), 0],
  sortBy: [frame.sortBy("a"), 3],
  limit: [frame.rename({ a: "b" }).limit(2), 2],
  slice: [frame.rename({ a: "b" }).slice(1), 2],
  concat: [frame.rename({ a: "b" }).concat(frame.rename({ a: "b" }), frame.rename({ a: "b" }).slice(3)), 6],
  groupBy: [frame.groupBy("a").aggregate({ n: fn.count() }), 3],
  join: [frame.join(frame, { on: "a" }), 2], // null matches nothing
  "all together": [frame.withColumns({ x: lit(1) }).rename({ a: "b" }).fillNull(0).filter(lit(true)).slice(1), 2],
};

for (const [name, [step, rows]] of Object.entries(STEPS)) {
  test(`${name}: constant and counted columns get every row`, () => {
    const repeat = (cell: unknown) => Array.from({ length: rows }, () => ({ n: cell }));
    assert.deepEqual(step.withColumns({ n: lit(1) }).select("n").toRows(), repeat(1));
    assert.deepEqual(step.withColumns({ n: fn.count().overAll() }).select("n").toRows(), repeat(BigInt(rows)));
    assert.equal(step.select().collect().length, rows);
  });
}
