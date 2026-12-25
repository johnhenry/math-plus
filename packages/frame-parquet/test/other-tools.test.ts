/** What hyparquet 1.35 and hyparquet-writer 0.18 add for files from and for other tools (issue #252). pyarrow is the oracle. */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, writeParquet } from "../src/index.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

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
