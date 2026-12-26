/** Text that starts with a byte order mark keeps it, though Arrow JS drops it from a cell (issue #270). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Dictionary, Field, Int32, List, Map_, Struct, Table, Utf8, type Vector, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit } from "../src/index.ts";

const M = "\ufeff";
/** With the mark at the start, twice, in the middle, at the end and alone; and text whose bytes also start with EF. */
const TEXTS = [`${M}id`, "id", null, `${M}${M}id`, `i${M}d`, `id${M}`, M, "", "\uff01", "\u00e9"];
const dictionary = () => new Dictionary(new Utf8(), new Int32()) as unknown as DataType;
const TYPES: [string, () => DataType][] = [["utf8", () => new Utf8() as DataType], ["dictionary", dictionary]];

const column = (values: readonly unknown[], type: DataType) => vectorFromArray(values as never[], type as never) as Vector;
const frame = (values: readonly unknown[], type: DataType) => Frame.fromArrow(new Table({ i: column(values.map((_, i) => i), new Int32()), s: column(values, type) } as never));
const cells = (f: Frame) => f.toRows().map((row) => row.s);

test("cells, one at a time and all together, in one chunk and in several", () => {
  for (const [name, type] of TYPES) {
    const one = frame(TEXTS, type());
    const parts = Frame.fromArrow(Frame.concat([one.slice(0, 1), one.slice(1, 4), one.slice(4, 4), one.slice(4, 10)]).toArrow());
    for (const f of [one, parts, one.slice(0, 10)]) {
      assert.deepEqual(cells(f), TEXTS, name);
      assert.deepEqual(f.getSeries("s").toArray(), TEXTS);
      assert.deepEqual(TEXTS.map((_, i) => f.getSeries("s").get(i)), TEXTS);
    }
    assert.deepEqual(cells(one.slice(3, 6)), TEXTS.slice(3, 6));
    assert.deepEqual(cells(one.slice(8, 10)), TEXTS.slice(8, 10));
    const table = one.toArrow();
    assert.deepEqual(cells(Frame.fromArrow(table.slice(3, 9))), TEXTS.slice(3, 9));
    assert.deepEqual(cells(Frame.fromArrow(table.slice(7).concat(table.slice(0, 5)))), [...TEXTS.slice(7), ...TEXTS.slice(0, 5)]);
  }
});

test("filter, sort, group, join, unique and a computed column tell the text with the mark from the one without", () => {
  for (const [name, type] of TYPES) {
    const f = frame(TEXTS, type());
    const at = (g: Frame) => g.getSeries("i").toArray();
    assert.deepEqual(at(f.filter(col("s").eq(lit(`${M}id`)))), [0], name);
    assert.deepEqual(at(f.filter(col("s").eq(lit("id")))), [1]);
    const sorted = TEXTS.filter((t) => t !== null).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    assert.deepEqual(cells(f.sortBy("s")), [...sorted, null]);
    assert.equal(f.groupBy("s").aggregate({ n: fn.count() }).length, TEXTS.length);
    assert.equal(f.getSeries("s").unique().length, TEXTS.length);
    const right = Frame.fromArrow(new Table({ s: column([`${M}id`, "id"], new Utf8() as DataType), r: column([10, 20], new Int32()) } as never));
    assert.deepEqual(f.join(right, { on: "s" }).toRows().map((row) => [row.i, row.r]), [[0, 10], [1, 20]]);
    assert.deepEqual(cells(f.withColumns({ s: col("s") })), TEXTS);
    assert.deepEqual(cells(f.fillNull({ s: `${M}none` })), TEXTS.map((t) => t ?? `${M}none`));
    assert.deepEqual(f.getSeries("s").cast(name === "utf8" ? "dictionary" : "utf8").toArray(), TEXTS);
  }
});

test("inside a list, a struct and a map", () => {
  for (const [name, type] of TYPES) {
    const struct = new Struct([new Field("a", type(), true), new Field("l", new List(new Field("item", type(), true)), true)]);
    const map = new Map_(new Field("entries", new Struct([new Field("key", type(), false), new Field("value", type(), true)]), false) as never);
    const cases: [DataType, unknown[]][] = [
      [new List(new Field("item", type(), true)) as DataType, [TEXTS, null, [], [`${M}id`]]],
      [struct as DataType, [{ a: `${M}id`, l: ["id", `${M}${M}id`, null] }, null, { a: null, l: [] }]],
      [map as unknown as DataType, [[[`${M}k`, `${M}v`], ["k", null]], [], [["k", "v"]]]],
    ];
    for (const [t, values] of cases) {
      const input = DataTypeName(t) === "Map" ? values.map((v) => new Map(v as [string, string][])) : values;
      const f = frame(input, t);
      assert.deepEqual(cells(f), values, `${name} ${t}`);
      assert.deepEqual(values.map((_, i) => f.getSeries("s").get(i)), values);
      assert.deepEqual(cells(f.filter(col("i").gte(lit(1)))), values.slice(1));
      assert.deepEqual(cells(f.withColumns({ s: col("s") })), values);
      assert.deepEqual(cells(f.slice(2, values.length)), values.slice(2));
      const table = f.toArrow(); // sliced by Arrow, which keeps the buffers
      assert.deepEqual(cells(Frame.fromArrow(table.slice(2))), values.slice(2));
      assert.deepEqual(cells(Frame.fromArrow(table.concat(table.slice(0, 1), table.slice(2)))), [...values, values[0], ...values.slice(2)]);
    }
  }
});

const DataTypeName = (type: DataType): string => String(type).split("<")[0] as string;

test("toCSV and toIPC write the mark, also when dictionaries are put together", () => {
  assert.equal(frame([`${M}id`, "id"], new Utf8() as DataType).toCSV(), `i,s\n0,${M}id\n1,id\n`);
  const both = frame(["id", `${M}id`], dictionary()).concat(frame([`${M}id`, `${M}${M}id`, "id"], dictionary()));
  assert.deepEqual(cells(Frame.fromIPC(both.toIPC())), ["id", `${M}id`, `${M}id`, `${M}${M}id`, "id"]);
});
