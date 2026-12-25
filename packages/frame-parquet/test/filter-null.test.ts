/** A Parquet `filter` that compares by order never returns a row without a value (issue #216). */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, Float64, Int32, Int64, Struct, Table, vectorFromArray } from "apache-arrow";
import type { ParquetQueryFilter } from "hyparquet";
import { col, Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, writeParquet } from "../src/index.ts";

const VALUES = [-2, -1, 0, null, 1, 2, null];
const COMPARE = { $gt: (v: number, t: number) => v > t, $gte: (v: number, t: number) => v >= t, $lt: (v: number, t: number) => v < t, $lte: (v: number, t: number) => v <= t };

async function withFile(fn: (read: (filter: ParquetQueryFilter) => Promise<unknown[]>, path: string) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-null-"));
  try {
    const path = join(dir, "n.parquet");
    const table = new Table({
      i: vectorFromArray(VALUES, new Int32()),
      f: vectorFromArray(VALUES, new Float64()),
      big: vectorFromArray(VALUES.map((v) => (v === null ? null : BigInt(v))), new Int64()),
      s: vectorFromArray(VALUES.map((x) => ({ x })), new Struct([new Field("x", new Int32(), true)])),
    } as never);
    await writeParquet(Frame.fromArrow(table), path, { rowGroupSize: 3 });
    await fn(async (filter) => (await readParquet(path, { filter })).getSeries("i").toArray(), path);
  } finally {
    rmSync(dir, { recursive: true });
  }
}

test("$gt, $gte, $lt and $lte skip nulls, like the Frame's own filter", async () => {
  await withFile(async (read, path) => {
    const frame = await readParquet(path);
    for (const [op, compare] of Object.entries(COMPARE)) {
      for (const target of [-5, -1, 0, 1, 5]) {
        const want = VALUES.filter((v) => v !== null && compare(v, target));
        assert.deepEqual(await read({ i: { [op]: target } } as never), want, `i ${op} ${target}`);
        assert.deepEqual(await read({ f: { [op]: target } } as never), want, `f ${op} ${target}`);
        assert.deepEqual(await read({ big: { [op]: BigInt(target) } } as never), want, `big ${op} ${target}`);
        assert.deepEqual(await read({ "s.x": { [op]: target } } as never), want, `s.x ${op} ${target}`);
        const method = op.slice(1) as "gt" | "gte" | "lt" | "lte";
        assert.deepEqual(frame.filter(col("i")[method](target)).getSeries("i").toArray(), want);
      }
    }
  });
});

test("the other operators keep their meaning, alone and combined", async () => {
  await withFile(async (read) => {
    assert.deepEqual(await read({ i: { $gte: -1, $lte: 1 } }), [-1, 0, 1]);
    assert.deepEqual(await read({ i: { $gte: -1, $nin: [0, 2] } }), [-1, 1]);
    assert.deepEqual(await read({ i: { $gte: -1, $ne: 0 } }), [-1, 1, 2]);
    assert.deepEqual(await read({ $or: [{ i: { $lt: -1 } }, { i: { $eq: null } }] }), [-2, null, null]);
    assert.deepEqual(await read({ $and: [{ i: { $gte: 0 } }, { f: { $lte: 1 } }] }), [0, 1]);
    assert.deepEqual(await read({ i: { $nin: [0] } }), [-2, -1, null, 1, 2, null]);
    assert.deepEqual(await read({ i: { $in: [null, 1] } }), [null, 1, null]);
    assert.deepEqual(await read({ i: null as never }), [null, null]);
    assert.deepEqual(await read({ i: 0 as never }), [0]);
    // "not (at least 0)" holds for a missing value, as "not (above 5)" always did
    assert.deepEqual(await read({ i: { $not: { $gte: 0 } } }), [-2, -1, null, null]);
    assert.deepEqual(await read({ i: { $not: { $gt: 5 } } }), VALUES);
    assert.deepEqual(await read({ $nor: [{ i: { $gte: 0 } }] }), [-2, -1, null, null]);
  });
});
