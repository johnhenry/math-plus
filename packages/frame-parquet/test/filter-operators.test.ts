/** A condition that says nothing which can be compared throws; it used to match every row (issue #267). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Int32, Table, vectorFromArray } from "apache-arrow";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquetFile, writeParquetBuffer } from "../src/index.ts";

const bytes = await writeParquetBuffer(Frame.fromArrow(new Table({ v: vectorFromArray([1, 2, null], new Int32()) } as never)));
const file = { byteLength: bytes.length, slice: async (start: number, end?: number) => new Uint8Array(bytes.subarray(start, end)).buffer };
const read = async (filter: unknown) => (await readParquetFile(file, { filter: filter as never })).getSeries("v").toArray();

test("an unknown operator throws and names the ones that exist, also beside a known one and inside others", async () => {
  const error = /the condition on "v" has an unknown operator "\$eqq" \(available: \$gt, \$gte, \$lt, \$lte, \$eq, \$ne, \$in, \$nin, \$not\)/;
  for (const v of [{ $eqq: 1 }, { $gt: 0, $eqq: 1 }, { $eqq: undefined }, { $not: { $eqq: 1 } }]) {
    await assert.rejects(read({ v }), error);
    await assert.rejects(read({ $and: [{ v: 1 }, { $or: [{ $nor: [{ v }] }] }] }), error);
  }
  await assert.rejects(read({ v: { x: 1, y: 2 } }), /unknown operator "x", "y"/);
});

test("a condition without an operator throws: {}, a Date, bytes, a Set", async () => {
  await assert.rejects(read({ v: {} }), /the condition on "v" has no operator \(available: /);
  await assert.rejects(read({ v: { $not: {} } }), /has no operator/);
  await assert.rejects(read({ v: new Date() }), /the condition on "v" is a Date; compare with the stored value/);
  await assert.rejects(read({ v: new Uint8Array([1]) }), /is a Uint8Array, which cannot be compared/);
  await assert.rejects(read({ v: new Set([1]) }), /is a Set, which cannot be compared/);
});

test("every operator still works, and so does an object without a prototype", async () => {
  const cases: [object, unknown[]][] = [
    [{ $eq: 1 }, [1]], [{ $ne: 1 }, [2, null]], [{ $gt: 1 }, [2]], [{ $gte: 1 }, [1, 2]], [{ $lt: 2 }, [1]], [{ $lte: 2 }, [1, 2]],
    [{ $in: [2, null] }, [2, null]], [{ $nin: [2] }, [1, null]], [{ $not: { $eq: 1 } }, [2, null]], [{ $not: 1 }, [2, null]],
    [Object.assign(Object.create(null) as object, { $eq: 1 }), [1]],
  ];
  for (const [v, want] of cases) assert.deepEqual(await read({ v }), want);
  assert.deepEqual(await read({}), [1, 2, null]);
});
