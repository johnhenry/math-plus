/** A column of a `concat` is nullable when it is nullable in any of the frames (issue #237). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Dictionary, Field, Int32, List, Map_, Schema, Struct, Table, Utf8 } from "apache-arrow";
import { col, Frame, lit } from "../src/index.ts";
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
