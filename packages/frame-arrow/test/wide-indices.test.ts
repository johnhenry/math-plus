/** Dictionary columns with int64 or uint64 indices, which Arrow JS cannot read itself (issue #249). */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type Data, Dictionary, Field, Int32, Int64, List, makeData, Struct, Table, tableToIPC, Uint64, Utf8, Vector, vectorFromArray } from "apache-arrow";
import { col, fn, Frame, lit } from "../src/index.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

type Wide = typeof Int64 | typeof Uint64;
const WIDE: [string, Wide][] = [["int64", Int64], ["uint64", Uint64]];
const LETTERS = ["x", "y", "z"];

/** Cells as numbers in `letters`, or null. The number under a null is one that no dictionary has. */
function cells(Index: Wide, numbers: (number | null)[], letters = LETTERS, ordered = false): Data {
  const type = new Dictionary(new Utf8(), new Index() as never, 7, ordered);
  const bits = new Uint8Array(8);
  numbers.forEach((n, i) => { if (n !== null) bits[i >> 3] = (bits[i >> 3] as number) | (1 << (i & 7)); });
  const data = new (Index === Int64 ? BigInt64Array : BigUint64Array)(numbers.map((n) => BigInt(n ?? 2 ** 40)));
  return makeData({ type, length: numbers.length, nullCount: numbers.filter((n) => n === null).length, nullBitmap: bits, data, dictionary: vectorFromArray(letters, new Utf8()) } as never) as Data;
}
const tableOf = (...chunks: Data[]) => new Table({ d: new Vector(chunks) } as never);
const NUMBERS = [2, null, 0, 1, 0];
const TEXTS = ["z", null, "x", "y", "x"];
const texts = (f: Frame) => f.toRows().map((row) => row.d);
const indicesOf = (t: Table) => String((t.schema.fields[0]?.type as unknown as Dictionary).indices);

test("every step can read such a column", () => {
  for (const [name, Index] of WIDE) {
    const table = tableOf(cells(Index, NUMBERS));
    assert.equal(indicesOf(table), name === "int64" ? "Int64" : "Uint64");
    const frame = Frame.fromArrow(table);
    assert.equal(frame.schema[0]?.dtype, "dictionary");
    assert.deepEqual(texts(frame), TEXTS);
    assert.deepEqual(frame.getSeries("d").toArray(), TEXTS);
    assert.deepEqual(frame.nullCount(), { d: 1 });
    assert.deepEqual(texts(frame.slice(1, 4)), TEXTS.slice(1, 4));
    assert.deepEqual(texts(frame.filter(col("d").eq(lit("x")))), ["x", "x"]);
    assert.deepEqual(texts(frame.sortBy("d")).slice(0, 4), ["x", "x", "y", "z"]);
    assert.equal(frame.groupBy("d").aggregate({ n: fn.count() }).length, 4);
    assert.deepEqual(texts(frame.concat(Frame.fromArrow(tableOf(cells(Index, [1, 0], ["q", "y"]))))), [...TEXTS, "y", "q"]);
    assert.equal(frame.toCSV(), Frame.fromArrow(new Table({ d: vectorFromArray(TEXTS, new Utf8()) })).toCSV());
  }
});

test("a slice of the Arrow table, two chunks with their own dictionaries, and an ordered dictionary", () => {
  for (const [, Index] of WIDE) {
    assert.deepEqual(texts(Frame.fromArrow(tableOf(cells(Index, NUMBERS)).slice(1, 4))), TEXTS.slice(1, 4));
    assert.deepEqual(texts(Frame.fromArrow(tableOf(cells(Index, NUMBERS), cells(Index, [1, null, 0], ["p", "x"])))), [...TEXTS, "x", null, "p"]);
    const ordered = Frame.fromArrow(tableOf(cells(Index, NUMBERS, LETTERS, true))).toArrow();
    assert.equal((ordered.schema.fields[0]?.type as unknown as Dictionary).isOrdered, true);
    assert.deepEqual(texts(Frame.fromArrow(tableOf(cells(Index, [])))), []);
  }
});

test("inside a list and a struct", () => {
  for (const [, Index] of WIDE) {
    const child = cells(Index, NUMBERS);
    const list = makeData({ type: new List(new Field("item", child.type, true)), length: 2, nullCount: 0, valueOffsets: Int32Array.of(0, 2, 5), child } as never) as Data;
    const struct = makeData({ type: new Struct([new Field("a", child.type, true)]), length: 5, nullCount: 0, children: [child] } as never) as Data;
    assert.deepEqual(texts(Frame.fromArrow(tableOf(list))), [["z", null], ["x", "y", "x"]]);
    assert.deepEqual(texts(Frame.fromArrow(tableOf(struct))), TEXTS.map((a) => ({ a })));
  }
});

/** An int64 or uint64 column of the cells `x` and the one with `index`. */
function withIndex(Index: Wide, index: bigint): Data {
  const type = new Dictionary(new Utf8(), new Index() as never, 7);
  const data = new (Index === Int64 ? BigInt64Array : BigUint64Array)([0n, index]);
  return makeData({ type, length: 2, nullCount: 0, data, dictionary: vectorFromArray(LETTERS, new Utf8()) } as never) as Data;
}

test("an index outside the dictionary throws, and names the column and the index", async () => {
  for (const [index, Index] of [[-1n, Int64], [3n, Int64], [5n, Uint64], [2n ** 31n, Int64], [2n ** 32n + 1n, Uint64], [2n ** 63n - 1n, Int64]] as [bigint, Wide][]) {
    const table = tableOf(withIndex(Index, index));
    const message = new RegExp(`column "d": a cell has the dictionary index ${index}, but the dictionary has 3 values`);
    assert.throws(() => Frame.fromArrow(table), message);
    assert.throws(() => Frame.fromIPC(tableToIPC(table, "file")), message);
    await assert.rejects(Frame.fromLazySource(table.schema, async () => table).collectAsync(), message);
  }
});

test("such an index under a null list or struct is no error, but one in a cell that is shown is", () => {
  const child = withIndex(Int64, 9n); // "x", and the index 9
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
});

test("from Arrow IPC, back to it, and from a lazy source", async () => {
  for (const [, Index] of WIDE) {
    const table = tableOf(cells(Index, NUMBERS));
    const frame = Frame.fromIPC(tableToIPC(table, "file"));
    assert.deepEqual(texts(frame), TEXTS);
    const again = Frame.fromIPC(frame.toIPC());
    assert.deepEqual(texts(again), TEXTS);
    assert.equal(indicesOf(again.toArrow()), "Int32");
    const lazy = Frame.fromLazySource(table.schema, async () => table);
    assert.deepEqual(texts(await lazy.filter(col("d").ne(lit("x"))).collectAsync()), ["z", "y"]);
    assert.equal(indicesOf((await lazy.collectAsync()).toArrow()), "Int32");
  }
});

test("a table without such a column stays the same object", () => {
  const narrow = new Table({ d: vectorFromArray(["a", "b"], new Dictionary(new Utf8(), new Int32())), n: vectorFromArray([1n, 2n], new Int64()) });
  assert.equal(Frame.fromArrow(narrow).toArrow(), narrow);
});

test("files from pyarrow, and a written one in pyarrow", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-wide-"));
  try {
    for (const [name] of WIDE) {
      const [from, to] = [join(dir, `${name}.arrow`), join(dir, `${name}-back.arrow`)];
      const make = `
import json, sys, pyarrow as pa
from pyarrow import ipc
d = pa.DictionaryArray.from_arrays(pa.array([2, None, 0, 1, 0], pa.${name}()), ["x", "y", "z"])
t = pa.table({"d": d})
with ipc.new_file(sys.argv[1], t.schema) as w: w.write_table(t)
print(json.dumps(str(t.schema.field("d").type)))
`;
      assert.match(String(runPyarrowJson(make, from)), new RegExp(`indices=${name}`));
      const frame = Frame.fromIPC(new Uint8Array(readFileSync(from)));
      assert.deepEqual(texts(frame), TEXTS);
      writeFileSync(to, frame.toIPC());
      const read = "import json, sys\nfrom pyarrow import ipc\nprint(json.dumps(ipc.open_file(sys.argv[1]).read_all()['d'].to_pylist()))";
      assert.deepEqual(runPyarrowJson(read, to), TEXTS);
    }
  } finally {
    rmSync(dir, { recursive: true });
  }
});
