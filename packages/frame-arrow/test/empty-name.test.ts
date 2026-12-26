/** A column or field whose name is empty keeps it through Arrow IPC (issue #242). */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Dictionary, Field, Int32, List, Struct, Table, Utf8, vectorFromArray } from "apache-arrow";
import { col, Frame, lit } from "../src/index.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

/** As text, because a type that was read is an Int where one that was made is an Int32. */
const described = (frame: Frame) => JSON.stringify(frame.schema);
const again = (frame: Frame) => Frame.fromIPC(frame.toIPC());

function assertSurvives(frame: Frame): void {
  const read = again(frame);
  assert.deepEqual(read.columns, frame.columns);
  assert.ok(read.columns.every((name) => typeof name === "string"));
  assert.deepEqual(described(read), described(frame));
  assert.deepEqual(read.toRows(), frame.toRows());
}

test("an empty column name stays empty, and a column called null keeps its name", () => {
  for (const csv of ['k,""\n1,2\n3,4\n', '""\n1\n', ",null\n1,2\n", "null,k\n1,2\n"]) assertSurvives(Frame.fromCSV(csv));
  const read = again(Frame.fromCSV(",null\n1,2\n"));
  assert.deepEqual(read.columns, ["", "null"]);
  assert.deepEqual(read.getSeries("").toArray(), [1n]);
  assertSurvives(read); // a second time
});

test("without rows, after filter and concat, and with dictionaries", () => {
  const frame = Frame.fromArrow(new Table({ k: vectorFromArray([1, 2, 3], new Int32()), "": vectorFromArray(["a", null, "b"], new Dictionary(new Utf8(), new Int32())) }));
  const other = Frame.fromArrow(new Table({ k: vectorFromArray([4], new Int32()), "": vectorFromArray(["c"], new Dictionary(new Utf8(), new Int32())) }));
  for (const f of [frame, frame.slice(0, 0), frame.filter(col("k").gt(lit(1))), frame.filter(col("k").gt(lit(9))), frame.concat(other)]) assertSurvives(f);
});

test("a field of a struct, and of a struct in a list", () => {
  const struct = new Struct([new Field("", new Int32(), true), new Field("null", new Utf8(), true)]);
  const s = vectorFromArray([{ "": 1, null: "x" }, null], struct as never);
  const l = vectorFromArray([[{ "": 1, null: "x" }], []], new List(new Field("item", struct, true)) as never);
  assertSurvives(Frame.fromArrow(new Table({ s, l } as never)));
});

test("toIPC leaves the frame itself as it was", () => {
  const frame = Frame.fromCSV('k,""\n1,2\n');
  frame.toIPC();
  assert.deepEqual(frame.toArrow().schema.names, ["k", ""]);
  assert.equal(typeof frame.columns[1], "string");
});

test("pyarrow reads the empty name", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-empty-name-"));
  try {
    const path = join(dir, "f.arrow");
    writeFileSync(path, Frame.fromCSV(",null\n1,2\n").toIPC());
    const script = "import json, sys\nfrom pyarrow import ipc\nt = ipc.open_file(sys.argv[1]).read_all()\nprint(json.dumps([t.column_names, [c.to_pylist() for c in t.columns]]))";
    assert.deepEqual(runPyarrowJson(script, path), [["", "null"], [[1], [2]]]);
  } finally {
    rmSync(dir, { recursive: true });
  }
});
