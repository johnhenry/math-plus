/** A column of a `concat` is nullable when it is nullable in any of the frames, and the table says what `.schema` says (issue #237). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Dictionary, Field, Int32, List, Map_, Schema, Struct, Table, Utf8 } from "apache-arrow";
import { col, desc, fn, Frame, lit } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";

const list = (nullable: boolean, type: DataType = new Int32()) => new List(new Field("item", type, nullable));
const struct = (nullable: boolean, type: DataType = new Int32()) => new Struct([new Field("x", type, nullable), new Field("y", new Utf8(), true)]);
const map = (nullable: boolean) =>
  new Map_(new Field("entries", new Struct([new Field("key", new Utf8(), false), new Field("value", new Int32(), nullable)]), false) as never) as unknown as DataType;

/** The type with the inner field nullable or not, one cell without and one with a null in it. */
const CASES: Record<string, [(nullable: boolean) => DataType, unknown, unknown]> = {
  int32: [() => new Int32(), 1, null],
  dictionary: [() => new Dictionary(new Utf8(), new Int32()) as unknown as DataType, "a", null],
  list: [list, [1], [null, 2]],
  struct: [struct, { x: 1, y: "a" }, { x: null, y: null }],
  map: [map, [["a", 1]], [["b", null]]],
  "list<struct>": [(n) => list(true, struct(n)), [{ x: 1, y: "a" }], [{ x: null, y: "b" }, null]],
  "struct<list>": [(n) => struct(false, list(n)), { x: [1], y: "a" }, { x: [null], y: "b" }],
  "list<dictionary>": [(n) => list(n, new Dictionary(new Utf8(), new Int32()) as unknown as DataType), ["a"], ["a", null]],
};
const frameOf = (type: DataType, cells: unknown[], nullable: boolean) => {
  const schema = new Schema([new Field("id", new Int32(), false), new Field("v", type, nullable)], new Map([["from", String(nullable)]]));
  return Frame.fromArrow(new Table(schema, { id: buildVector(cells.map((_, i) => i), new Int32()), v: buildVector(cells, type) } as never));
};
/** What is nullable in the type of `v`: the column first, then the fields in it. */
const flags = (f: Field): boolean[] => [f.nullable, ...(["List", "Struct", "Map"].some((t) => f.type.toString().startsWith(t)) ? (f.type.children as Field[]).flatMap(flags) : [])];
const field = (frame: Frame) => frame.toArrow().schema.fields[1] as Field;

test("concat: nullable when the column or the inner field is nullable in any frame", async () => {
  for (const [name, [typeOf, cell, withNull]] of Object.entries(CASES)) {
    const [strict, loose] = [frameOf(typeOf(false), [cell, cell], false), frameOf(typeOf(true), [withNull, cell], true)];
    const want = flags(new Field("v", typeOf(true), true));
    const lazy = Frame.fromLazySource(strict.toArrow().schema, async () => strict.toArrow());
    for (const [how, frame] of Object.entries({
      both: strict.concat(loose),
      reversed: loose.concat(strict),
      three: Frame.concat([strict, strict, loose]),
      "without the rows": strict.concat(loose.limit(0)),
      "only the rows of the second": strict.limit(0).concat(loose),
      "no rows": strict.limit(0).concat(loose.limit(0)),
      lazy: await lazy.concat(loose).collectAsync(),
    })) {
      const label = `${name}, ${how}`;
      assert.deepEqual(flags(field(frame)), want, label);
      assert.deepEqual(flags(new Field("v", (frame.schema[1] as { arrowType: DataType }).arrowType, frame.schema[1]?.nullable)), want, `${label}: schema`);
      const { type } = frame.toArrow().getChild("v") as unknown as { type: DataType };
      assert.deepEqual(flags(new Field("v", type, true)), want, `${label}: vector`);
      assert.equal(frame.schema[0]?.nullable, false, label);
      if (name.includes("dictionary")) continue; // two dictionaries in one file: issue #236
      const read = Frame.fromIPC(frame.toIPC());
      assert.deepEqual(read.toRows(), frame.toRows(), label);
      assert.deepEqual(flags(field(read)), want, `${label}: IPC`);
    }
    assert.deepEqual(strict.concat(loose).getSeries("v").toArray(), [cell, cell, withNull, cell], name);
    assert.equal(strict.concat(loose).filter(lit(true)).withColumns({ w: col("v") }).schema[2]?.nullable, true, name);
    assert.deepEqual(flags(field(strict.concat(strict))), flags(new Field("v", typeOf(false), false)), `${name}, nothing is nullable`);
  }
});

test("concat keeps the metadata of the first schema and does not change the frames", () => {
  const [strict, loose] = [frameOf(struct(false), [{ x: 1, y: "a" }], false), frameOf(struct(true), [null], true)];
  assert.equal(strict.concat(loose).toArrow().schema.metadata.get("from"), "false");
  assert.deepEqual([flags(field(strict)), flags(field(loose))], [[false, false, true], [true, true, true]]);
});

test("a map's entries and keys do not become nullable: Arrow does not allow it", () => {
  const withFlags = (entries: boolean, key: boolean, value: boolean) =>
    new Map_(new Field("entries", new Struct([new Field("key", new Utf8(), key), new Field("value", new Int32(), value)]), entries) as never) as unknown as DataType;
  const [good, bad] = [frameOf(withFlags(false, false, false), [[["a", 1]]], true), frameOf(withFlags(true, true, true), [[["b", null]]], true)];
  for (const both of [good.concat(bad), bad.concat(good)]) {
    assert.deepEqual(flags(field(both)), [true, false, false, true]);
    assert.deepEqual(both.getSeries("v").toArray(), both.toRows().map((row) => row.v));
    assert.deepEqual(flags(field(Frame.fromIPC(both.toIPC()))), [true, false, false, true]);
  }
});

test("after every step, .schema, toArrow() and the file agree on what is nullable", async () => {
  for (const [name, [typeOf, cell]] of Object.entries(CASES)) {
    for (const inner of [false, true]) {
      const f = frameOf(typeOf(inner), [cell, cell], false);
      const other = f.rename({ v: "w" });
      const steps: Record<string, Frame> = {
        filter: f.filter(lit(true)),
        "filter, no rows": f.filter(lit(false)),
        sortBy: f.sortBy(desc("id")),
        withColumns: f.withColumns({ n: lit(1), c: col("v") }),
        dropNull: f.dropNull(),
        fillNull: f.fillNull({ id: 0 }),
        rename: f.rename({ v: "u" }),
        select: f.select("v"),
        "limit after filter": f.filter(lit(true)).limit(1),
        aggregate: f.groupBy("id").aggregate({ n: fn.count() }),
        inner: f.join(other, { on: "id" }),
        left: f.join(other, { on: "id", how: "left" }),
        right: f.join(other, { on: "id", how: "right" }),
        outer: f.join(other, { on: "id", how: "outer" }),
        "concat with filter": f.concat(f.filter(lit(true))),
        "concat with sortBy": f.concat(f.sortBy("id")),
        lazy: await Frame.fromLazySource(f.toArrow().schema, async () => f.filter(lit(true)).toArrow()).filter(lit(true)).collectAsync(),
      };
      for (const [step, frame] of Object.entries(steps)) {
        const label = `${name}, ${inner}, ${step}`;
        const planned = frame.schema.map((d) => flags(new Field(d.name, d.arrowType, d.nullable)));
        assert.deepEqual((frame.toArrow().schema.fields as Field[]).map(flags), planned, label);
        if (name.includes("dictionary")) continue; // a concat or a join with itself has two dictionaries: issue #236
        const read = Frame.fromIPC(frame.toIPC());
        assert.deepEqual((read.toArrow().schema.fields as Field[]).map(flags), planned, `${label}: file`);
        assert.deepEqual(read.toRows(), frame.toRows(), label);
      }
      assert.deepEqual(flags(field(steps.filter as Frame)), flags(new Field("v", typeOf(inner), false)), name);
    }
  }
});

test("a column with nulls is written as nullable, also when its source says that it is not", async () => {
  const lying = frameOf(new Int32(), [1, null], false);
  const lazy = await Frame.fromLazySource(lying.toArrow().schema, async () => lying.toArrow()).collectAsync();
  for (const frame of [lying.filter(lit(true)), lazy]) assert.equal(field(Frame.fromIPC(frame.toIPC())).nullable, true);
});
