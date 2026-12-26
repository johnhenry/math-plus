/** A struct with two fields of one name is refused; one of the two values would be lost (issue #239). */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { parquetSchema, type SchemaElement } from "hyparquet";
import { readParquet, scanParquetLazy } from "../src/index.ts";
import { mapNamedColumns } from "../src/schema.ts";
import { PYARROW_SKIP_REASON, PYTHON } from "./helpers.ts";

const error = /column "s" .* two fields of one struct are called "x"/;

test("the schema of a struct with two fields of one name is refused, at every level", () => {
  const leaf = (name: string): SchemaElement => ({ name, type: "INT32", repetition_type: "OPTIONAL" });
  const group = (name: string, num_children: number): SchemaElement => ({ name, num_children, repetition_type: "OPTIONAL" });
  const columns = (schema: SchemaElement[]) => () => mapNamedColumns(parquetSchema({ schema: [{ name: "root", num_children: 1 }, ...schema] } as never), ["s"]);
  assert.throws(columns([group("s", 2), leaf("x"), leaf("x")]), error);
  assert.throws(columns([group("s", 1), group("a", 3), leaf("x"), leaf("y"), leaf("x")]), error);
  assert.equal(columns([group("s", 2), leaf("x"), leaf("y")])().length, 1);
});

test("a file from pyarrow with such a struct", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, async () => {
  const dir = await mkdtemp(join(tmpdir(), "frame-parquet-struct-names-"));
  try {
    const path = join(dir, "twice.parquet");
    execFileSync(PYTHON as string, ["-c", `
import sys, pyarrow as pa, pyarrow.parquet as pq
s = pa.StructArray.from_arrays([pa.array([1]), pa.array([2])], fields=[pa.field("x", pa.int64()), pa.field("x", pa.int64())])
pq.write_table(pa.table([pa.array([7]), s], names=["k", "s"]), sys.argv[1])
`, path]);
    await assert.rejects(readParquet(path), error);
    await assert.rejects(scanParquetLazy(path), error);
    assert.deepEqual((await readParquet(path, { columns: ["k"] })).toRows(), [{ k: 7n }]);
  } finally {
    await rm(dir, { recursive: true });
  }
});
