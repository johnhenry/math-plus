/** Frames of which only a later one is nullable can be concatenated and written (issue #237). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Field, Int32, List, Schema, Struct, Table, vectorFromArray } from "apache-arrow";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquetFile, writeParquetBuffer } from "../src/index.ts";

test("writeParquet of a concat whose later frame has nulls", async () => {
  const list = (n: boolean) => new List(new Field("item", new Int32(), n));
  const struct = (n: boolean) => new Struct([new Field("x", new Int32(), n)]);
  const cases: [(n: boolean) => DataType, unknown[], unknown[]][] = [
    [() => new Int32(), [1, 2], [null, 3]],
    [list, [[1], [2]], [[null, 3], null]],
    [struct, [{ x: 1 }, { x: 2 }], [{ x: null }, null]],
  ];
  for (const [typeOf, a, b] of cases) {
    const [strict, loose] = ([[a, false], [b, true]] as const).map(([cells, n]) =>
      Frame.fromArrow(new Table(new Schema([new Field("v", typeOf(n), n)]), { v: vectorFromArray(cells, typeOf(n)) } as never)),
    ) as [Frame, Frame];
    const bytes = await writeParquetBuffer(strict.concat(loose));
    const read = await readParquetFile({ byteLength: bytes.length, slice: async (start: number, end?: number) => new Uint8Array(bytes.subarray(start, end)).buffer });
    assert.deepEqual(read.getSeries("v").toArray(), [...a, ...b]);
  }
});
