/** A Date in a `filter` is compared in the unit of the column (issue #283). */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, DateDay, Field, Int32, Int64, List, Struct, Table, TimestampMicrosecond, TimestampMillisecond, TimestampNanosecond, Utf8 } from "apache-arrow";
import type { AsyncBuffer, ParquetQueryFilter } from "hyparquet";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, readParquetFile, writeParquetBuffer } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const DAY = 86_400_000;
const days = (n: number) => new Date(Date.UTC(2024, 2, 1) + n * DAY);
/** Before 1970, days from 2024-03-01 on, and null. */
const DATES = [new Date(-DAY), days(0), days(1), null, days(2), days(3)];
const UNITS: [string, bigint, DataType[]][] = [
  ["ms", 1n, [new TimestampMillisecond(null), new TimestampMillisecond("UTC")]],
  ["us", 1000n, [new TimestampMicrosecond(null), new TimestampMicrosecond("UTC")]],
  ["ns", 1_000_000n, [new TimestampNanosecond(null), new TimestampNanosecond("UTC")]],
];
const COLUMNS = Object.fromEntries([
  ...UNITS.flatMap(([unit, perMs, types]) => types.map((type, k) => [k ? `${unit}_utc` : unit, { type, values: DATES.map((d) => d && BigInt(d.getTime()) * perMs) }])),
  ["date", { type: new DateDay(), values: DATES.map((d) => d && d.getTime() / DAY) }],
]) as Record<string, { type: DataType; values: unknown[] }>;

const fileOf = async (columns: Record<string, { type: DataType; values: unknown[] }>): Promise<AsyncBuffer> => {
  const table = new Table(Object.fromEntries(Object.entries(columns).map(([name, { type, values }]) => [name, buildVector(values, type)])) as never);
  const bytes = await writeParquetBuffer(Frame.fromArrow(table), { rowGroupSize: 2 });
  return { byteLength: bytes.length, slice: async (start: number, end?: number) => new Uint8Array(bytes.subarray(start, end)).buffer };
};
const i = { type: new Int32(), values: DATES.map((_, k) => k) };
/** `filter` is not typed: the type of hyparquet has no plain values. */
const rowsOf = async (file: AsyncBuffer, filter: object) => (await readParquetFile(file, { filter: filter as ParquetQueryFilter, columns: ["i"] })).getSeries("i").toArray();

/** What each condition finds, with day(0) in row 1 and a null in row 3. */
const CONDITIONS: [unknown, number[]][] = [
  [days(0), [1]],
  [{ $eq: days(1) }, [2]],
  [{ $ne: days(1) }, [0, 1, 3, 4, 5]],
  [{ $gt: days(1) }, [4, 5]],
  [{ $gte: days(1) }, [2, 4, 5]],
  [{ $lt: days(1) }, [0, 1]],
  [{ $lte: days(1) }, [0, 1, 2]],
  [{ $gte: days(0), $lt: days(2) }, [1, 2]],
  [{ $in: [days(0), null, days(3)] }, [1, 3, 5]],
  [{ $nin: [days(0), days(3)] }, [0, 2, 3, 4]],
  [{ $not: { $lt: days(2) } }, [3, 4, 5]],
  [{ $not: days(0) }, [0, 2, 3, 4, 5]],
  [new Date(-DAY), [0]],
  [{ $gt: new Date(days(1).getTime() + 1) }, [4, 5]],
  [{ $lt: new Date(days(1).getTime() + 1) }, [0, 1, 2]],
  [new Date(days(1).getTime() + 1), []],
];

test("every operator and the plain form, for ms, us, ns and dates, with and without a time zone", async () => {
  const file = await fileOf({ i, ...COLUMNS });
  for (const name of Object.keys(COLUMNS)) {
    for (const [condition, want] of CONDITIONS) {
      assert.deepEqual(await rowsOf(file, { [name]: condition }), want, `${name} ${JSON.stringify(condition)}`);
    }
    const nested = { $and: [{ i: { $gte: 0 } }, { $or: [{ [name]: days(0) }, { $nor: [{ [name]: { $lt: days(3) } }] }] }] };
    assert.deepEqual(await rowsOf(file, nested), [1, 3, 5]);
  }
});

test("in a struct field, an element of a list, and for a value finer than a millisecond", async () => {
  const us = new TimestampMicrosecond(null);
  const at = (d: Date | null) => d && BigInt(d.getTime()) * 1000n;
  const file = await fileOf({
    i,
    s: { type: new Struct([new Field("t", us, true)]), values: DATES.map((d) => ({ t: at(d) })) },
    l: { type: new List(new Field("item", us, true)), values: DATES.map((d) => [at(d)]) },
    fine: { type: us, values: DATES.map((d) => d && (at(d) as bigint) + 1n) },
  });
  assert.deepEqual(await rowsOf(file, { "s.t": { $gt: days(1) } }), [4, 5]);
  assert.deepEqual(await rowsOf(file, { "l.0": days(1) }), [2]);
  assert.deepEqual(await rowsOf(file, { fine: days(1) }), []);
  assert.deepEqual(await rowsOf(file, { fine: { $gt: days(1) } }), [2, 4, 5]);
  await assert.rejects(rowsOf(file, { l: { $in: [days(1)] } }), /the condition on "l" has a Date, but it is not a timestamp or date column/);
});

test("a Date on another column, and an invalid one, throw", async () => {
  const file = await fileOf({ i, big: { type: new Int64(), values: DATES.map(() => 1n) }, text: { type: new Utf8(), values: DATES.map(() => "a") }, ms: COLUMNS.ms as never });
  for (const name of ["i", "big", "text"]) {
    for (const condition of [days(0), { $gte: days(0) }, { $in: [1, days(0)] }, { $not: { $eq: days(0) } }]) {
      const error = new RegExp(`the condition on "${name}" has a Date, but it is not a timestamp or date column`);
      await assert.rejects(rowsOf(file, { [name]: condition }), error);
    }
  }
  await assert.rejects(rowsOf(file, { ms: { $lt: new Date(NaN) } }), /the condition on "ms" has an invalid Date/);
});

test("row groups are skipped as for the stored value", async () => {
  const n = 40_000;
  for (const [name, { type }] of Object.entries(COLUMNS)) {
    const perMs = UNITS.find(([unit]) => name.startsWith(unit))?.[1];
    const stored = (k: number) => (perMs ? BigInt(k * DAY) * perMs : k);
    const table = new Table({ t: buildVector(Array.from({ length: n }, (_, k) => stored(k)), type) } as never);
    const bytes = await writeParquetBuffer(Frame.fromArrow(table), { rowGroupSize: 1000 });
    const run = async (value: unknown) => {
      let read = 0;
      const slice = async (start: number, end = bytes.length) => ((read += end - start), new Uint8Array(bytes.subarray(start, end)).buffer);
      const frame = await readParquetFile({ byteLength: bytes.length, slice }, { filter: { t: { $gte: value } } as never, initialFetchSize: 1000 });
      return { read, cells: frame.getSeries("t").toArray() };
    };
    const [byDate, byValue] = [await run(new Date((n - 5) * DAY)), await run(stored(n - 5))];
    assert.deepEqual(byDate.cells, Array.from({ length: 5 }, (_, k) => stored(n - 5 + k)), name);
    assert.equal(byDate.read, byValue.read);
    assert.ok(byDate.read < bytes.length / 2, `${name}: read ${byDate.read} of ${bytes.length} bytes`);
  }
});

test("files from pyarrow", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, async () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-date-"));
  try {
    const path = join(dir, "d.parquet");
    runPyarrowJson(`
import datetime, json, pyarrow as pa, pyarrow.parquet as pq
ms = json.loads("${JSON.stringify(DATES.map((d) => d && d.getTime()))}")
at = [None if m is None else datetime.datetime(1970, 1, 1) + datetime.timedelta(milliseconds=m) for m in ms]
cols = {"i": pa.array(range(len(ms)), pa.int32()), "date": pa.array([a and a.date() for a in at], pa.date32())}
for u in ("ms", "us", "ns"):
  cols[u] = pa.array(at, pa.timestamp(u)); cols[u + "_utc"] = pa.array(at, pa.timestamp(u, tz="UTC"))
pq.write_table(pa.table(cols), ${JSON.stringify(path)}, row_group_size=2)
print(json.dumps(True))
`);
    for (const name of Object.keys(COLUMNS)) {
      for (const [condition, want] of CONDITIONS) {
        const frame = await readParquet(path, { filter: { [name]: condition } as ParquetQueryFilter });
        assert.deepEqual(frame.getSeries("i").toArray(), want, `${name} ${JSON.stringify(condition)}`);
      }
    }
  } finally {
    rmSync(dir, { recursive: true });
  }
});
