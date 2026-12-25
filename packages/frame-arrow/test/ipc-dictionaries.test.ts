/** `toIPC()` of a frame whose batches have their own dictionaries, as after `concat` (issue #236). */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Dictionary, Field, Int32, Int8, List, Map_, Struct, Table, tableToIPC, Uint8, Utf8, type Vector, vectorFromArray } from "apache-arrow";
import { col, Frame, lit } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const dictionary = () => new Dictionary(new Utf8(), new Int32()) as unknown as DataType;
const one = (d: Vector, i = [...Array(d.length).keys()]) => Frame.fromArrow(new Table({ i: vectorFromArray(i, new Int32()), d }));
const of = (values: (string | null)[], type = dictionary()) => one(vectorFromArray(values, type as never));
const numbersOf = (frame: Frame) => (frame.toArrow().getChild("d") as Vector).data.map((d) => [...(d.values as Int32Array).subarray(0, d.length)]);

const list = () => new List(new Field("item", dictionary(), true));
const struct = () => new Struct([new Field("x", dictionary(), true), new Field("l", list(), true)]);
const map = () => new Map_(new Field("entries", new Struct([new Field("key", dictionary(), false), new Field("value", dictionary(), true)]), false) as never) as unknown as DataType;

const CASES: Record<string, () => Frame> = {
  "two dictionaries": () => of(["x", null, "y", "x"]).concat(of(["q", "x", null])),
  "three frames, one without values": () => Frame.concat([of(["x"]), of([null, null]), of(["b", "x", "a"])]),
  "frame and its filter": () => of(["a", "b", "c", "a"]).concat(of(["a", "b", "c", "a"]).filter(col("d").ne(lit("a")))),
  "slices": () => of(["a", null, "b", "c"]).slice(1, 3).concat(of(["c", "d", null, "a"]).slice(1, 3)),
  list: () => one(buildVector([["x", null], null, [], ["y"]], list())).slice(0, 4).concat(one(buildVector([["y", "q"], ["x"]], list())).slice(1, 1)),
  struct: () => one(buildVector([{ x: "a", l: ["b"] }, null], struct())).concat(one(buildVector([{ x: "b", l: ["a", "b"] }, { x: null, l: null }], struct()))),
  map: () => one(buildVector([[["a", "v"]], null], map())).concat(one(buildVector([[["b", "a"], ["a", null]], []], map()))),
  "one column twice": () => {
    const [a, b] = [of(["x", "y"]), of(["y", "z"])].map((f) => f.withColumns({ e: col("d") }));
    return (a as Frame).concat(b as Frame);
  },
};

test("a frame with several dictionaries is written and read back", () => {
  for (const [name, make] of Object.entries(CASES)) {
    const frame = make();
    const read = Frame.fromIPC(frame.toIPC());
    assert.deepEqual(read.toRows(), frame.toRows(), name);
    assert.deepEqual(read.schema.map((f) => [f.name, f.dtype, f.nullable]), frame.schema.map((f) => [f.name, f.dtype, f.nullable]), name);
    assert.deepEqual(read.nullCount(), frame.nullCount(), name);
    assert.deepEqual(Frame.fromIPC(read.concat(frame, read.filter(lit(true))).toIPC()).toRows(), [...frame.toRows(), ...frame.toRows(), ...frame.toRows()], `${name}, again`);
  }
});

test("the values are in one dictionary, and the frame itself does not change", () => {
  const frame = CASES["two dictionaries"]!();
  const read = Frame.fromIPC(frame.toIPC());
  assert.deepEqual(numbersOf(read), [[0, 0, 1, 0], [2, 0, 0]]); // x, y, q
  assert.deepEqual([...new Set((read.toArrow().getChild("d") as Vector).data.map((d) => d.dictionary))].map((d) => d?.toArray()), [["x", "y", "q"]]);
  assert.deepEqual(numbersOf(frame), [[0, 0, 1, 0], [0, 1, 0]]);
  assert.deepEqual(frame.toIPC(), frame.toIPC());
});

test("more values than the number type of the dictionary holds", () => {
  for (const [Numbers, size, width] of [[Int8, 64, 8], [Int8, 65, 32], [Uint8, 128, 8], [Uint8, 129, 32]] as const) {
    const values = (prefix: string) => Array.from({ length: size }, (_, i) => `${prefix}${i}`);
    const type = () => new Dictionary(new Utf8(), new Numbers()) as unknown as DataType;
    const read = Frame.fromIPC(of(values("a"), type()).concat(of(values("b"), type())).toIPC());
    assert.deepEqual(read.getSeries("d").toArray(), [...values("a"), ...values("b")]);
    assert.equal(((read.schema[1] as { arrowType: DataType }).arrowType as Dictionary).indices.bitWidth, width, `${size}`);
  }
});

test("an ordered dictionary stays ordered only when no value is added at the end", () => {
  const ordered = (values: string[]) => of(values, new Dictionary(new Utf8(), new Int32(), null, true) as unknown as DataType);
  const isOrdered = (frame: Frame) => ((Frame.fromIPC(frame.toIPC()).toArrow().schema.fields[1] as Field).type as Dictionary).isOrdered;
  assert.equal(isOrdered(ordered(["low", "high"]).concat(ordered(["high"]))), true);
  assert.equal(isOrdered(ordered(["low", "high"]).concat(ordered(["middle"]))), false);
});

test("a stream whose dictionary is replaced can be written as a file", () => {
  const frame = CASES["two dictionaries"]!();
  const read = Frame.fromIPC(tableToIPC(frame.toArrow(), "stream"));
  assert.deepEqual(Frame.fromIPC(read.toIPC()).toRows(), read.toRows());
});

test("pyarrow oracle: files of frames with several dictionaries", { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean }, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-dictionaries-"));
  try {
    const names = Object.keys(CASES);
    for (const name of names) writeFileSync(join(dir, name), (CASES[name] as () => Frame)().toIPC());
    const read = runPyarrowJson(`
import json, os, sys
import pyarrow as pa
def read(name):
    t = pa.ipc.open_file(os.path.join(sys.argv[1], name)).read_all()
    t.validate(full=True)
    return t.to_pylist()
print(json.dumps({name: read(name) for name in os.listdir(sys.argv[1])}))
`, dir) as Record<string, unknown[]>;
    for (const name of names) assert.deepEqual(read[name], JSON.parse(JSON.stringify((CASES[name] as () => Frame)().toRows())), name);
  } finally {
    rmSync(dir, { recursive: true });
  }
});
