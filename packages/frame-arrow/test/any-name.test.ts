/** Columns and struct fields may be called anything, also "__proto__" and the names that every object inherits (issue #240). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, Int32, List, Struct, Table, Timestamp, TimeUnit, Utf8, vectorFromArray } from "apache-arrow";
import { col, desc, fn, Frame, lit, stringifyRows } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";

const NAMES = ["__proto__", "constructor", "toString", "hasOwnProperty", "valueOf", "toJSON", "2", "1", "length", ""];
const pairsOf = (rows: Record<string, unknown>[]) => rows.map((row) => Object.entries(row).sort(([a], [b]) => (a < b ? -1 : 1)));
const object = (pairs: [string, unknown][]) => Object.fromEntries(pairs) as Record<string, never>;

for (const n of NAMES) {
  test(`every operation keeps a column called "${n}" and the others`, async () => {
    const f = Frame.fromCSV(`k,${n === "" ? '""' : n},z\n1,10,a\n2,,b\n1,30,c\n`);
    const check = (frame: Frame, columns: string[], rows: unknown[][], label: string) => {
      assert.deepEqual(frame.columns, columns, label);
      assert.deepEqual(frame.toArrow().schema.names, columns, `${label}: table`);
      assert.deepEqual(pairsOf(frame.toRows()), pairsOf(rows.map((row) => object(columns.map((c, i) => [c, row[i]])))), `${label}: rows`);
      assert.deepEqual(pairsOf(JSON.parse(stringifyRows(frame.toRows()))).map((r) => r.map(([k]) => k)), rows.map(() => [...columns].sort()), `${label}: JSON`);
      assert.equal(frame.toCSV().split("\n")[0], columns.join(","), `${label}: CSV`);
    };
    const all = [[1n, 10n, "a"], [2n, null, "b"], [1n, 30n, "c"]];
    const names = ["k", n, "z"];
    check(f, names, all, "fromCSV");
    check(Frame.fromCSV("1,10,a\n", { header: names, hasHeader: false }), names, [all[0]!], "header");
    if (n !== "") check(Frame.fromIPC(f.toIPC()), names, all, "IPC"); // Arrow writes an empty name as none, and reads it as "null"
    check(await Frame.fromLazySource(f.toArrow().schema, async () => f.toArrow()).collectAsync(), names, all, "lazy");
    check(f.select(n, "k"), [n, "k"], all.map(([a, b]) => [b, a]), "select");
    check(f.drop("z"), ["k", n], all.map((r) => r.slice(0, 2)), "drop");
    check(f.rename(object([[n, "x"]])), ["k", "x", "z"], all, "rename from");
    check(f.rename({ k: "x" }), ["x", n, "z"], all, "rename another");
    check(Frame.fromCSV("k,b,z\n1,10,a\n2,,b\n1,30,c\n").rename({ b: n }), names, all, "rename to");
    check(f.withColumns({ q: col(n) }), [...names, "q"], all.map((r) => [...r, r[1]]), "withColumns from");
    check(f.drop(n).withColumns(object([[n, lit(1)]])), ["k", "z", n], all.map((r) => [r[0], r[2], 1]), "withColumns to");
    check(f.filter(col(n).gt(lit(5n))), names, [all[0]!, all[2]!], "filter");
    check(f.sortBy(desc(n)), names, [all[2]!, all[0]!, all[1]!], "sortBy");
    check(f.dropNull(n), names, [all[0]!, all[2]!], "dropNull");
    check(f.fillNull(object([[n, 5n]])), names, [all[0]!, [2n, 5n, "b"], all[2]!], "fillNull");
    check(f.fillNull({ k: 5n }), names, all, "fillNull another");
    check(f.limit(0), names, [], "no rows");
    check(f.filter(lit(false)), names, [], "filter without rows");
    check(Frame.concat([f, f.select("z", n, "k")]), names, [...all, ...all], "concat");
    check(f.groupBy(n).aggregate({ c: fn.count() }), [n, "c"], [[10n, 1n], [null, 1n], [30n, 1n]], "groupBy");
    check(f.groupBy("k").aggregate(object([[n, fn.count()]])), ["k", n], [[1n, 2n], [2n, 1n]], "aggregate");
    check(f.join(f.drop("k").rename({ z: "y" }), { on: n }), [...names, "y"], [[1n, 10n, "a", "a"], [1n, 30n, "c", "c"]], "join on");
    check(f.join(Frame.fromCSV(`k,v\n2,7\n`), { on: "k", how: "right" }), [...names, "v"], [[2n, null, "b", 7n]], "join");
    check(f.join(f.drop("z"), { on: "k", how: "inner" }).limit(1), [...names, `${n}_right`], [[1n, 10n, "a", 10n]], "join with suffix");
    assert.deepEqual(Object.entries(f.nullCount()).sort(), Object.entries(object([["k", 0], [n, 1], ["z", 0]])).sort());
    assert.deepEqual(f.getSeries(n).toArray(), [10n, null, 30n]);
  });

  test(`a struct keeps a field called "${n}", also in a list and when it is built again`, () => {
    for (const [type, value] of [[new Int32(), 7], [new Timestamp(TimeUnit.MICROSECOND), 7n]] as const) {
      const struct = new Struct([new Field("a", new Utf8(), true), new Field(n, type, true)]);
      const cell = object([["a", "q"], [n, value]]);
      const list = new List(new Field("item", struct, true));
      const frame = Frame.fromArrow(new Table({ i: vectorFromArray([2, 1, 3], new Int32()), s: buildVector([{ a: "only" }, cell, null], struct), l: buildVector([null, [cell, null], []], list) }));
      const sorted = frame.sortBy("i"); // builds every column again
      const [first, second, third] = sorted.toRows() as Record<string, never>[];
      assert.deepEqual(Object.entries(first!.s), Object.entries(cell));
      assert.deepEqual(Object.entries(first!.l[0]), Object.entries(cell));
      assert.deepEqual(Object.entries(second!.s), Object.entries(object([["a", "only"], [n, null]])));
      assert.equal(third!.s, null);
      assert.deepEqual(sorted.join(sorted.select("s").withColumns({ found: lit(1) }), { on: "s" }).getSeries("i").toArray(), [1, 2]);
    }
  });
}
