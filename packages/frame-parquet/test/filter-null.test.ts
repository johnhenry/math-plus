/** A Parquet `filter` that compares by order never returns a row without a value (issue #216), a field of a null struct is null (issue #257), and every key holds (issue #260). */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, Float64, Int32, Int64, List, Struct, Table, Utf8, vectorFromArray } from "apache-arrow";
import type { ParquetQueryFilter } from "hyparquet";
import { col, Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, scanParquet, scanParquetLazy, writeParquet } from "../src/index.ts";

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

test("a field of a null struct is null for every operator, on every route", async () => {
  // row 0 has no struct, row 1 has one without a value; pyarrow and polars count both as null
  const NONE = [0, 1], A = [2], B = [3], ALL = [...NONE, ...A, ...B];
  const without = (rows: number[]) => ALL.filter((i) => !rows.includes(i));
  const cases: [unknown, number[]][] = [
    [null, NONE], [{ $eq: null }, NONE], [{ $ne: null }, [...A, ...B]], [{ $eq: "a" }, A], [{ $ne: "a" }, without(A)],
    [{ $in: [null] }, NONE], [{ $in: ["a", null] }, [...NONE, ...A]], [{ $in: ["a"] }, A],
    [{ $nin: [null] }, [...A, ...B]], [{ $nin: ["a", null] }, B], [{ $nin: ["a"] }, without(A)],
    [{ $gt: "a" }, B], [{ $lte: "b" }, [...A, ...B]], [{ $gte: "a", $ne: "b" }, A], [{ $ne: null, $nin: ["b"] }, A], [{ $eq: null, $in: ["a"] }, []],
  ];
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-null-"));
  try {
    const path = join(dir, "v.parquet");
    const v = vectorFromArray([null, { x: null }, { x: "a" }, { x: "b" }], new Struct([new Field("x", new Utf8(), true)]));
    const table = new Table({ i: vectorFromArray(ALL, new Int32()), v, flat: vectorFromArray([null, null, "a", "b"], new Utf8()) } as never);
    for (const rowGroupSize of [1, 2, 9]) {
      await writeParquet(Frame.fromArrow(table), path, { rowGroupSize });
      const routes = [
        (filter: ParquetQueryFilter) => readParquet(path, { filter }),
        (filter: ParquetQueryFilter) => scanParquet(path, { filter }),
        async (filter: ParquetQueryFilter) => (await scanParquetLazy(path, { filter })).collectAsync(),
      ];
      for (const [r, route] of routes.entries()) {
        for (const column of ["v.x", "flat"]) {
          for (const [condition, want] of cases) {
            const plain = { [column]: condition } as ParquetQueryFilter;
            const filters: [ParquetQueryFilter, number[]][] = [
              [plain, want], [{ $nor: [plain] }, without(want)], [{ $and: [plain, { $or: [plain] }] }, want],
              [{ [column]: { $not: condition } } as ParquetQueryFilter, without(want)],
              [{ [column]: { $not: { $not: condition } } } as ParquetQueryFilter, want],
              [{ ...plain, i: { $gte: 1 } } as ParquetQueryFilter, want.filter((i) => i >= 1)],
            ];
            for (const [filter, rows] of filters) {
              assert.deepEqual((await route(filter)).getSeries("i").toArray(), rows, `${r} ${rowGroupSize} ${JSON.stringify(filter)}`);
            }
          }
        }
      }
    }
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test("$eq null on a list column means the list, not a null in it", async () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-null-"));
  try {
    const path = join(dir, "l.parquet");
    const l = vectorFromArray([null, [null], [1]], new List(new Field("item", new Int32(), true)));
    await writeParquet(Frame.fromArrow(new Table({ i: vectorFromArray([0, 1, 2], new Int32()), l } as never)), path);
    const read = async (filter: ParquetQueryFilter) => (await readParquet(path, { filter })).getSeries("i").toArray();
    assert.deepEqual(await read({ l: { $eq: null } }), [0]);
    assert.deepEqual(await read({ l: { $ne: null } }), [1, 2]);
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test("every key of a filter holds, also next to $and, $or and $nor, at every depth and on every route", async () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-keys-"));
  try {
    const path = join(dir, "k.parquet");
    const rows = Array.from({ length: 12 }, (_, i) => i);
    await writeParquet(Frame.fromCSV(`i,j\n${rows.map((i) => `${i},${i % 3}`).join("\n")}\n`), path, { rowGroupSize: 2 });
    type Holds = (i: number) => boolean;
    const keys: [ParquetQueryFilter, Holds][] = [
      [{ $or: [{ i: { $eq: 0n } }, { i: { $gte: 5n } }] }, (i) => i === 0 || i >= 5],
      [{ $and: [{ i: { $gte: 2n } }, { j: { $ne: 1n } }] }, (i) => i >= 2 && i % 3 !== 1],
      [{ $nor: [{ i: { $eq: 6n } }, { j: { $gt: 1n } }] }, (i) => !(i === 6 || i % 3 > 1)],
      [{ i: { $lt: 10n } }, (i) => i < 10],
      [{ j: 0n } as never, (i) => i % 3 === 0],
    ];
    const filters: [ParquetQueryFilter, Holds][] = [];
    for (let set = 1; set < 2 ** keys.length; set++) {
      const used = keys.filter((_, k) => set & (2 ** k));
      const all: Holds = (i) => used.every(([, holds]) => holds(i));
      for (const order of [used, [...used].reverse()]) {
        const filter = Object.assign({}, ...order.map(([f]) => f)) as ParquetQueryFilter;
        filters.push([filter, all], [{ $nor: [filter] }, (i) => !all(i)]);
        filters.push([{ $or: [{ $and: [filter] }, { i: { $eq: 1n } }], j: { $lte: 1n } } as never, (i) => (all(i) || i === 1) && i % 3 <= 1]);
      }
    }
    for (const [filter, holds] of filters) {
      const want = rows.filter(holds);
      const read = [readParquet(path, { filter }), scanParquet(path, { filter }), scanParquetLazy(path, { filter }).then((f) => f.collectAsync())];
      for (const frame of await Promise.all(read)) {
        const name = JSON.stringify(filter, (_, v) => (typeof v === "bigint" ? Number(v) : v));
        assert.deepEqual(frame.getSeries("i").toArray().map(Number), want, name);
      }
    }
  } finally {
    rmSync(dir, { recursive: true });
  }
});
