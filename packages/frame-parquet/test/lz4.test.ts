/**
 * LZ4_RAW files of other writers (test/fixtures/generate_lz4.py). hyparquet-compressors before 1.1.2 got the length of most
 * repeats wrong: some columns read as other text without an error, others threw (issue #247).
 */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { readParquet } from "../src/index.ts";
import { FIXTURES_DIR } from "./helpers.ts";

const TEXTS = Array.from({ length: 400 }, (_, n) => `${(n * 7919) % 10007}:${"ab".repeat(n % 5)}${"x".repeat(n)}`);

for (const writer of ["polars", "duckdb"]) {
  const file = new URL(`lz4_${writer}.parquet`, FIXTURES_DIR).pathname;

  test(`an LZ4_RAW file from ${writer} reads back as the stored values`, async () => {
    const frame = await readParquet(file);
    assert.deepEqual(frame.getSeries("s").toArray(), TEXTS);
    assert.deepEqual(frame.getSeries("n").toArray().map(Number), TEXTS.map((_, n) => n));
  });

  // in the polars file, this column gave other text without an error
  test(`short repeats in an LZ4_RAW file from ${writer}`, async () => {
    const frame = await readParquet(file, { columns: ["letters"] });
    assert.deepEqual(frame.getSeries("letters").toArray(), TEXTS.map((_, n) => String.fromCharCode(97 + (n % 26)).repeat(12)));
  });
}
