/** What hyparquet 1.35 and hyparquet-writer 0.18 fix, and what they add for other tools (issues #252, #255 and #256). */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Field, Int32, Struct, Table, vectorFromArray } from "apache-arrow";
import { parquetMetadata } from "hyparquet";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, writeParquet, writeParquetBuffer } from "../src/index.ts";
import { FIXTURES_DIR, PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON };

async function withFile(fn: (path: string) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-tools-"));
  try {
    await fn(join(dir, "t.parquet"));
  } finally {
    rmSync(dir, { recursive: true });
  }
}

test("text with the encoding DELTA_BYTE_ARRAY in v1 pages can be read", oracle, async () => {
  await withFile(async (path) => {
    const values = runPyarrowJson(`
import json, pyarrow as pa, pyarrow.parquet as pq
values = [None if i % 5 == 0 else f"prefix{i // 7}" for i in range(200)]
pq.write_table(pa.table({"s": values}), ${JSON.stringify(path)}, data_page_version="1.0", use_dictionary=False, column_encoding={"s": "DELTA_BYTE_ARRAY"})
print(json.dumps(values))
`);
    assert.deepEqual((await readParquet(path)).getSeries("s").toArray(), values);
  });
});

test("pyarrow uses the minimum and maximum of a written file, and they are right", oracle, async () => {
  await withFile(async (path) => {
    const s = ["b", "\u{1F600}", "\uFF5E", null, `${"x".repeat(30)}\u{1F600}`, "é", "", "a"];
    const n = [3n, -1n, null, 2n ** 62n + 1n, 0n, -(2n ** 62n), 7n, 7n];
    const text = (v: unknown) => (v === null ? "" : `"${String(v)}"`);
    const frame = Frame.fromCSV(`s,n\n${s.map((v, i) => `${text(v)},${n[i] ?? ""}`).join("\n")}\n`);
    await writeParquet(frame, path, { rowGroupSize: 2 });
    const [used, wrong] = runPyarrowJson(`
import json, pyarrow.compute as pc, pyarrow.dataset as ds, pyarrow.parquet as pq
path = ${JSON.stringify(path)}
meta, table = pq.ParquetFile(path).metadata, pq.read_table(path)
used = all(meta.row_group(g).column(c).statistics.has_min_max for g in range(meta.num_row_groups) for c in range(2))
wrong = []
for name in table.column_names:
    for value in table[name].drop_null().unique().to_pylist():
        for op in ("equal", "less", "less_equal", "greater", "greater_equal", "not_equal"):
            want = pc.sum(getattr(pc, op)(table[name], value)).as_py() or 0
            if ds.dataset(path).count_rows(filter=getattr(pc, op)(ds.field(name), value)) != want: wrong.append([name, op, value])
print(json.dumps([used, wrong]))
`) as [boolean, unknown[]];
    assert.deepEqual([used, wrong], [true, []]);
  });
});

const LONG_TEXTS = ["東京都渋谷区神南一丁目", "Hôtel de la Gaîté", `${"x".repeat(15)}é`];

test("a filter finds text whose 16th byte is inside a character", async () => {
  await withFile(async (path) => {
    for (const s of LONG_TEXTS) {
      await writeParquet(Frame.fromCSV(`s\n${s}\n${s}\n`), path);
      for (const filter of [{ s: { $eq: s } }, { s: { $gte: s } }, { s: { $lte: s } }, { s: { $in: [s] } }]) {
        assert.equal((await readParquet(path, { filter })).length, 2, `${s} ${Object.keys(filter.s)[0]}`);
      }
    }
  });
});

// written with frame-parquet 0.0.5 (hyparquet-writer 0.16.6): each text twice, one row group per text
test("a filter finds such text in a file from an earlier version, whose minimum and maximum are wrong", async () => {
  const path = new URL("text_statistics_0_16_6.parquet", FIXTURES_DIR).pathname;
  assert.deepEqual((await readParquet(path)).getSeries("s").toArray(), LONG_TEXTS.flatMap((s) => [s, s]));
  for (const s of LONG_TEXTS) assert.deepEqual((await readParquet(path, { filter: { s: { $eq: s } } })).getSeries("s").toArray(), [s, s]);
});

test("a written file names this package and its version", async () => {
  const { version } = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")) as { version: string };
  const bytes = await writeParquetBuffer(Frame.fromCSV("s\na\n"));
  assert.equal(parquetMetadata(bytes.slice().buffer).created_by, `math-plus-frame-parquet version ${version}`);
});

test("`$not` on a field of a struct", async () => {
  await withFile(async (path) => {
    const v = vectorFromArray([{ x: 1 }, { x: 5 }], new Struct([new Field("x", new Int32(), true)]));
    await writeParquet(Frame.fromArrow(new Table({ v } as never)), path);
    const read = await readParquet(path, { filter: { "v.x": { $not: { $gt: 2 } } } });
    assert.deepEqual(read.getSeries("v").toArray(), [{ x: 1 }]);
  });
});

// written with polars: pl.DataFrame({"b": [b"x" * 63 + "é".encode()]}).write_parquet(path)
test("a filter finds a binary value whose minimum and maximum were cut inside a character", async () => {
  const path = new URL("binary_polars.parquet", FIXTURES_DIR).pathname;
  const b = `${"x".repeat(63)}é`;
  for (const condition of [{ $eq: b }, { $in: [b] }, { $gte: b }, { $lte: b }]) {
    assert.deepEqual((await readParquet(path, { filter: { b: condition } })).getSeries("b").toArray(), [b]);
  }
});
