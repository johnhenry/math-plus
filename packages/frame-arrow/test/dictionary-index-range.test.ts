/** A dictionary cell whose index is not in the dictionary is an error, not "" or null (issue #274; for 64 bits, #249). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type Data, Dictionary, Field, Int16, Int32, Int64, Int8, List, makeData, Struct, Table, tableToIPC, Uint16, Uint32, Uint64, Uint8, Utf8, Vector, vectorFromArray } from "apache-arrow";
import { Frame } from "../src/index.ts";

type Kind = [new () => unknown, { name: string; from(values: never[]): unknown }];
const KINDS = {
  int8: [Int8, Int8Array], uint8: [Uint8, Uint8Array], int16: [Int16, Int16Array], uint16: [Uint16, Uint16Array],
  int32: [Int32, Int32Array], uint32: [Uint32, Uint32Array], int64: [Int64, BigInt64Array], uint64: [Uint64, BigUint64Array],
} satisfies Record<string, Kind>;
const { int8, uint8, int16, uint16, int32, uint32, int64, uint64 } = KINDS;
const CASES: [number | bigint, Kind][] = [
  [-1, int8], [3, uint8], [-1, int16], [40000, uint16], [-1, int32], [3, int32], [2 ** 31 - 1, int32], [2 ** 32 - 1, uint32],
  [-1n, int64], [3n, int64], [5n, uint64], [2n ** 31n, int64], [2n ** 32n + 1n, uint64], [2n ** 63n - 1n, int64],
];
const LETTERS = ["x", "y", "z"];
const tableOf = (...chunks: Data[]) => new Table({ d: new Vector(chunks) } as never);
const texts = (f: Frame) => f.toRows().map((row) => row.d);

/** A column of the cells `x` and the one with `index`. */
function withIndex([Index, Values]: Kind, index: number | bigint): Data {
  const type = new Dictionary(new Utf8(), new Index() as never, 7);
  const data = Values.from([0, index].map((v) => (Values.name.startsWith("Big") ? BigInt(v) : Number(v))) as never[]);
  return makeData({ type, length: 2, nullCount: 0, data, dictionary: vectorFromArray(LETTERS, new Utf8()) } as never) as Data;
}

test("an index outside the dictionary throws, and names the column and the index", async () => {
  for (const [index, Index] of CASES) {
    const table = tableOf(withIndex(Index, index));
    const message = new RegExp(`column "d": a cell has the dictionary index ${index}, but the dictionary has 3 values`);
    assert.throws(() => Frame.fromArrow(table), message);
    assert.throws(() => Frame.fromIPC(tableToIPC(table, "file")), message);
    await assert.rejects(Frame.fromLazySource(table.schema, async () => table).collectAsync(), message);
  }
});

test("such an index under a null list or struct is no error, but one in a cell that is shown is", () => {
  for (const kind of [KINDS.int64, KINDS.int32, KINDS.uint8]) checkHidden(withIndex(kind, 9)); // "x", and the index 9
});

function checkHidden(child: Data): void {
  const nulls = (...valid: number[]) => ({ nullBitmap: Uint8Array.of(valid.reduce((bits, v, i) => bits | (v << i), 0)), nullCount: valid.filter((v) => v === 0).length });
  const struct = (...valid: number[]) => makeData({ type: new Struct([new Field("a", child.type, true)]), length: 2, ...nulls(...valid), children: [child] } as never) as Data;
  const list = (offsets: number[], item: Data, ...valid: number[]) =>
    makeData({ type: new List(new Field("item", item.type, true)), length: valid.length, ...nulls(...valid), valueOffsets: Int32Array.from(offsets), child: item } as never) as Data;
  assert.deepEqual(texts(Frame.fromArrow(tableOf(struct(1, 0)))), [{ a: "x" }, null]);
  assert.deepEqual(texts(Frame.fromArrow(tableOf(list([0, 1, 1, 2, 2], child, 1, 1, 0, 1)))), [["x"], [], null, []]);
  assert.deepEqual(texts(Frame.fromArrow(tableOf(list([0, 1], child, 1)))), [["x"]]); // not in any list
  assert.deepEqual(texts(Frame.fromArrow(tableOf(list([0, 2], struct(1, 0), 1)))), [[{ a: "x" }, null]]);
  for (const data of [struct(1, 1), list([0, 1, 1, 2], child, 1, 1, 1), list([0, 2], struct(1, 1), 1)]) {
    assert.throws(() => Frame.fromArrow(tableOf(data)), /column "d": a cell has the dictionary index 9/);
  }
}

test("a wrong index under a null cell is no error, and neither is a chunk without rows", () => {
  const type = new Dictionary(new Utf8(), new Int32(), 7);
  const dictionary = vectorFromArray(LETTERS, new Utf8());
  const data = makeData({ type, length: 3, nullCount: 1, nullBitmap: Uint8Array.of(0b101), data: Int32Array.of(2, 99, 0), dictionary } as never) as Data;
  const empty = makeData({ type, length: 0, nullCount: 0, data: new Int32Array(0) } as never) as Data;
  const table = tableOf(data, empty);
  const frame = Frame.fromArrow(table);
  assert.equal(frame.toArrow(), table); // not copied
  assert.deepEqual(texts(frame), ["z", null, "x"]);
  assert.deepEqual(texts(Frame.fromArrow(tableOf(withIndex(int32, 9)).slice(0, 1))), ["x"]); // the wrong cell is cut off
  assert.throws(() => Frame.fromArrow(tableOf(data, withIndex(int32, 9))), /index 9/); // in the second chunk
});
