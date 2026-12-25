/** `toIPC()` of a frame without rows is a file that pyarrow can open, also with dictionary columns (issue #219). */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Dictionary, Field, Int32, List, Map_, RecordBatchFileReader, Struct, Table, Utf8, vectorFromArray } from "apache-arrow";
import { Frame, lit } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const dictionary = () => new Dictionary(new Utf8(), new Int32());
const frame = Frame.fromArrow(
  new Table({
    i: vectorFromArray([1, 2], new Int32()),
    d: vectorFromArray(["a", "b"], dictionary()),
    l: vectorFromArray([["a"], ["b", "c"]], new List(new Field("item", dictionary(), true))),
    s: vectorFromArray([{ x: "a" }, { x: "b" }], new Struct([new Field("x", dictionary(), true)])),
  } as never),
);
const entries = new Struct([new Field("key", new Utf8(), false), new Field("value", new Int32(), true)]);
const map = new Map_(new Field("entries", entries, false) as never) as unknown as DataType;
const struct = new Struct([new Field("x", new Int32(), true), new Field("y", new List(new Field("item", new Int32(), true)), true)]);
const columns = (type: DataType) => new Table({ i: buildVector([], new Int32()), l: buildVector([], type) });
const EMPTY: Record<string, Frame> = {
  "map column": Frame.fromArrow(columns(map)),
  "struct column": Frame.fromArrow(columns(struct)),
  "map column, filtered": Frame.fromArrow(columns(map)).filter(lit(true)),
  "batch without children": Frame.fromArrow(columns(struct).select(["i", "l"])).concat(Frame.fromArrow(columns(struct))),
  filter: frame.filter(lit(false)),
  sortBy: frame.limit(0).sortBy("i"),
  withColumns: frame.slice(2).withColumns({ i: lit(1) }),
  fillNull: frame.slice(1, 1).fillNull({ i: 0 }),
  dropNull: frame.slice(1, 1).dropNull(),
  slice: frame.slice(1, 1),
  concat: frame.filter(lit(false)).concat(frame.slice(0, 0)),
};

test("a file without rows has no record batch, and reads back with every column", () => {
  for (const [name, empty] of Object.entries(EMPTY)) {
    const bytes = empty.toIPC();
    assert.equal((RecordBatchFileReader.from(bytes) as unknown as { open(): { numRecordBatches: number } }).open().numRecordBatches, 0, name);
    const read = Frame.fromIPC(bytes);
    assert.deepEqual([read.length, read.columns, read.toRows()], [0, empty.columns, []], name);
    assert.deepEqual(read.sortBy("i").getSeries("l").toArray(), [], name);
    if (empty.columns.includes("d") && name !== "withColumns") assert.deepEqual(read.concat(frame).toRows(), frame.toRows(), name); // i is float64 there
  }
});

test("a batch without rows between others is left out", () => {
  const table = frame.toArrow();
  const mixed = Frame.fromArrow(new Table(table.schema, [...table.slice(1, 1).batches, ...table.batches, ...table.slice(0, 0).batches]));
  const reader = RecordBatchFileReader.from(mixed.toIPC()) as unknown as { open(): { numRecordBatches: number } };
  assert.equal(reader.open().numRecordBatches, 1);
  assert.deepEqual(Frame.fromIPC(mixed.toIPC()).toRows(), frame.toRows());
});

test("pyarrow oracle: files without rows", { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean }, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-empty-"));
  try {
    for (const [name, empty] of Object.entries(EMPTY)) writeFileSync(join(dir, name), empty.toIPC());
    const read = runPyarrowJson(`
import json, os
import pyarrow as pa
def read(path):
    t = pa.ipc.open_file(path).read_all()
    t.validate(full=True)
    return [t.num_rows, t.column_names]
print(json.dumps({n: read(os.path.join(${JSON.stringify(dir)}, n)) for n in os.listdir(${JSON.stringify(dir)})}))`);
    assert.deepEqual(read, Object.fromEntries(Object.entries(EMPTY).map(([name, empty]) => [name, [0, empty.columns]])));
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test("limit() and slice() work on a table without a record batch", () => {
  const none = Frame.fromArrow(new Table(frame.toArrow().schema));
  for (const step of [none.limit(1), none.slice(0, 1), none.slice(-1), none.limit(1).filter(lit(true)).limit(1)]) {
    assert.deepEqual([step.length, step.columns, step.toRows()], [0, frame.columns, []]);
    assert.deepEqual(Frame.fromIPC(step.toIPC()).columns, frame.columns);
  }
});
