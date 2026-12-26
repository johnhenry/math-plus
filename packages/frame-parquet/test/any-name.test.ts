/** Columns and struct fields may be called anything, also "__proto__" and the names that every object inherits (issue #240). */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { DateDay, Field, Int32, List, makeData, Struct, Table, Utf8, Vector, vectorFromArray } from "apache-arrow";
import { col, Frame, lit } from "@johnhenry/math-plus-frame-arrow";
import type { ParquetQueryFilter } from "hyparquet";
import { readParquet, readParquetFile, scanParquet, scanParquetLazy, writeParquet, writeParquetBuffer } from "../src/index.ts";
import { PYARROW_SKIP_REASON, PYTHON } from "./helpers.ts";

const NAMES = ["__proto__", "constructor", "toString", "hasOwnProperty", "valueOf", "toJSON", "2", "1", "proto", "proto_"];
const object = (pairs: [string, unknown][]) => Object.fromEntries(pairs) as Record<string, never>;
const bufferOf = (bytes: Uint8Array) => ({ byteLength: bytes.length, slice: async (start: number, end?: number) => new Uint8Array(bytes.subarray(start, end)).buffer });

/** Column `n` of integers and column "s" of structs with the text field "a" and the integer field `n`. */
function frameWith(n: string): Frame {
  const struct = new Struct([new Field("a", new Utf8(), true), new Field(n, new Int32(), true)]);
  const child = (values: unknown[], type: Int32 | Utf8) => vectorFromArray(values as never[], type as never).data[0];
  const s = makeData({ type: struct, length: 2, nullCount: 0, children: [child(["p", null], new Utf8()), child([5, 6], new Int32())] } as never);
  const cols = Frame.fromCSV(`k,${n},proto2\n1,10,x\n2,,y\n`);
  const withStruct = Frame.fromArrow(new Table({ k: cols.getSeries("k").toVector(), s: new Vector([s as never]) }));
  return cols.join(withStruct, { on: "k" });
}

for (const n of NAMES) {
  test(`Parquet keeps a column and a struct field called "${n}"`, async () => {
    const frame = frameWith(n);
    const names = ["k", n, "proto2", "s"];
    const file = bufferOf(await writeParquetBuffer(frame));
    const expected = frame.toRows().map((row) => Object.entries(row));
    assert.deepEqual(Object.entries(frame.toRows()[0]!.s as object), Object.entries(object([["a", "p"], [n, 5]])));

    const read = await readParquetFile(file);
    assert.deepEqual(read.columns, names);
    assert.deepEqual(read.toArrow().schema.names, names);
    assert.deepEqual(read.toRows().map((row) => Object.entries(row)), expected);
    assert.deepEqual(read.toRows().map((row) => Object.entries(row.s as object)), frame.toRows().map((row) => Object.entries(row.s as object)));
    assert.deepEqual((await readParquetFile(file, { columns: [n, "k"] })).columns, [n, "k"]);
    const filters: ParquetQueryFilter[] = [object([[n, { $gt: 5n }]]), { $and: [object([[n, { $ne: null }]])] }, { k: { $eq: 1n } }];
    for (const filter of filters) {
      const some = await readParquetFile(file, { filter });
      assert.deepEqual(some.toRows().map((row) => Object.entries(row)), expected.slice(0, 1));
      assert.deepEqual((await readParquetFile(file, { filter, columns: [n] })).getSeries(n).toArray(), [10n]);
    }

    const dir = await mkdtemp(join(tmpdir(), "frame-parquet-names-"));
    try {
      for (const i of [0, 1]) await writeParquet(frame, join(dir, `${i}.parquet`));
      const lazy = (await scanParquetLazy(join(dir, "*.parquet"))).filter(col(n).gt(lit(5n)));
      assert.deepEqual(lazy.columns, names);
      assert.deepEqual((await lazy.select(n).collectAsync()).getSeries(n).toArray(), [10n, 10n]);
      assert.deepEqual((await scanParquet(join(dir, "*.parquet"))).toRows().map((row) => Object.entries(row)), [...expected, ...expected]);
    } finally {
      await rm(dir, { recursive: true });
    }
  });
}

test("columns called like the name that stands for __proto__ while reading do not collide with it", async () => {
  const names = ["proto", "__proto__", "proto_", "proto__"];
  const file = bufferOf(await writeParquetBuffer(Frame.fromCSV(`${names.join(",")}\n1,2,3,4\n`)));
  assert.deepEqual((await readParquetFile(file)).toRows().map((row) => Object.entries(row)), [names.map((name, i) => [name, BigInt(i + 1)])]);
});

test("a filter on a column that the file does not have names it as written, and never means __proto__", async () => {
  const dir = await mkdtemp(join(tmpdir(), "frame-parquet-names-"));
  try {
    const [has, lacks] = [join(dir, "has.parquet"), join(dir, "lacks.parquet")];
    await writeParquet(frameWith("__proto__"), has);
    await writeParquet(Frame.fromCSV("k,other\n1,2\n"), lacks);
    const routes: ((path: string, filter: ParquetQueryFilter) => Promise<Frame>)[] = [
      (path, filter) => readParquet(path, { filter }),
      (path, filter) => scanParquet(path, { filter }),
      async (path, filter) => (await scanParquetLazy(path, { filter })).collectAsync(),
    ];
    const shapes: ((f: ParquetQueryFilter) => ParquetQueryFilter)[] = [(f) => f, (f) => ({ $and: [{ k: { $gt: 0n } } as ParquetQueryFilter, { $or: [f] }] })];
    for (const read of routes) {
      for (const shape of shapes) {
        for (const [path, name] of [[has, "proto"], [has, "proto_"], [lacks, "__proto__"], [lacks, "proto"]] as const) {
          for (const key of [name, `${name}.x`]) {
            await assert.rejects(read(path, shape(object([[key, { $gt: 1n }]]))), new RegExp(`\\\`filter\\\`: no such column "${name}" \\(available: `), `${path} ${key}`);
          }
        }
        // the struct field "__proto__" holds 5 and 6; there is no field "proto"
        assert.equal((await read(has, shape(object([["s.__proto__", { $gt: 5 }]])))).length, 1);
        await assert.rejects(read(has, shape(object([["s.proto", { $gt: 5 }]]))), /"s" has no field "proto" \(available: /);
        assert.equal((await read(has, shape({ $or: [object([["s.__proto__", { $gt: 99 }]]), object([["__proto__", { $eq: 10n }]])] }))).length, 1);
      }
    }
  } finally {
    await rm(dir, { recursive: true });
  }
});

test("a list of structs, a date and a nullable column called __proto__", async () => {
  const struct = new Struct([new Field("__proto__", new DateDay(), true)]);
  const dates = makeData({ type: new DateDay(), length: 2, nullCount: 0, data: new Int32Array([3, 4]) } as never);
  const items = makeData({ type: struct, length: 2, nullCount: 0, children: [dates] } as never);
  const list = makeData({ type: new List(new Field("item", struct, true)), length: 2, nullCount: 0, valueOffsets: new Int32Array([0, 1, 2]), child: items } as never);
  const frame = Frame.fromArrow(new Table({ l: new Vector([list as never]) })).rename({ l: "__proto__" });
  const read = await readParquetFile(bufferOf(await writeParquetBuffer(frame)));
  assert.deepEqual(read.getSeries("__proto__").toArray(), [[object([["__proto__", 3]])], [object([["__proto__", 4]])]]);
  assert.equal(Object.keys((read.getSeries("__proto__").toArray() as object[][])[0]![0]!)[0], "__proto__");
});

test("pyarrow and this package read each other's files with these names", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, async () => {
  const dir = await mkdtemp(join(tmpdir(), "frame-parquet-names-"));
  try {
    const [ours, theirs] = [join(dir, "ours.parquet"), join(dir, "theirs.parquet")];
    const frame = Frame.fromCSV("__proto__,constructor,2,1\n1,2,3,4\n");
    await writeParquet(frame, ours);
    const script = `
import sys, json, pyarrow as pa, pyarrow.parquet as pq
t = pq.read_table(sys.argv[1])
print(json.dumps([t.column_names, t.to_pylist()]))
s = pa.array([{"__proto__": 1, "toString": None}], pa.struct([("__proto__", pa.int32()), ("toString", pa.string())]))
pq.write_table(pa.table([pa.array([7]), s, pa.array([[("k", 1)]], pa.map_(pa.string(), pa.int32()))], names=["__proto__", "s", "constructor"]), sys.argv[2])
`;
    const [names, rows] = JSON.parse(execFileSync(PYTHON as string, ["-c", script, ours, theirs], { encoding: "utf8" })) as [string[], object[]];
    assert.deepEqual(names, frame.columns);
    assert.deepEqual(Object.entries(rows[0]!).sort(), Object.entries(object([["__proto__", 1], ["constructor", 2], ["1", 4], ["2", 3]])).sort());
    const read = await scanParquet(theirs);
    assert.deepEqual(read.columns, ["__proto__", "s", "constructor"]);
    assert.deepEqual([read.getSeries("__proto__").toArray(), read.getSeries("constructor").toArray()], [[7n], [[["k", 1]]]]);
    assert.deepEqual(Object.entries(read.getSeries("s").toArray()[0] as object), Object.entries(object([["__proto__", 1], ["toString", null]])));
  } finally {
    await rm(dir, { recursive: true });
  }
});
