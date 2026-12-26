/** Files whose footer does not fit the schema or the file. Each of them could end the process with an unhandled rejection. */
import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type FileMetaData, parquetMetadata } from "hyparquet";
import { parquetWriteBuffer } from "hyparquet-writer";
import { lazyParquetFrame, readParquet, readParquetFile, scanParquet, scanParquetLazy } from "../src/index.ts";
import { FIXTURES_DIR } from "./helpers.ts";

/** Two columns, "first" and "other", with the pages of `broken` overwritten and the footer changed by `damage`. */
function damagedFile(broken: 0 | 1, damage: (footer: Buffer, metadata: FileMetaData) => void): Buffer {
  const columnData = ["first", "other"].map((name, i) => ({ name, data: Array.from({ length: 40 }, (_, k) => k * (i + 1)), type: "INT32" as const }));
  const bytes = Buffer.from(parquetWriteBuffer({ columnData }));
  const metadata = parquetMetadata(new Uint8Array(bytes).buffer);
  const chunk = metadata.row_groups[0]!.columns[broken]!.meta_data!;
  const start = Number(chunk.dictionary_page_offset ?? chunk.data_page_offset);
  bytes.fill(0xff, start, start + Number(chunk.total_compressed_size));
  damage(bytes.subarray(bytes.length - 8 - metadata.metadata_length, bytes.length - 8), metadata);
  return bytes;
}

/** Changes the last place in the footer that holds the thrift number `value`, which must be there. */
function changeNumber(footer: Buffer, value: bigint, change: (at: number) => void): void {
  const varint: number[] = [];
  let rest = value * 2n; // zigzag
  for (; rest > 127n; rest >>= 7n) varint.push(Number(rest & 127n) | 128);
  varint.push(Number(rest));
  const at = footer.lastIndexOf(Buffer.from(varint));
  assert.notEqual(at, -1);
  change(at);
}
const offsetOfOther = (metadata: FileMetaData): bigint => metadata.row_groups[0]!.columns[1]!.meta_data!.data_page_offset;

/** Every way to read `bytes` must fail with `message`, and leave no unhandled rejection. */
async function refusedEverywhere(bytes: Buffer, message: RegExp): Promise<void> {
  const unhandled: unknown[] = [];
  const listener = (reason: unknown) => unhandled.push(reason);
  process.on("unhandledRejection", listener);
  const dir = await mkdtemp(join(tmpdir(), "math-plus-damaged-"));
  try {
    const path = join(dir, "damaged.parquet");
    await writeFile(path, bytes);
    const file = { byteLength: bytes.length, slice: async (start: number, end?: number) => new Uint8Array(bytes.subarray(start, end)).buffer };
    const routes: Record<string, () => Promise<unknown>> = {
      readParquet: () => readParquet(path),
      "readParquet, small first read": () => readParquet(path, { initialFetchSize: 16 }),
      scanParquet: () => scanParquet(path),
      scanParquetLazy: async () => (await scanParquetLazy(path)).collectAsync(),
      readParquetFile: () => readParquetFile(file),
      lazyParquetFrame: async () => (await lazyParquetFrame(file)).collectAsync(),
    };
    for (const [name, route] of Object.entries(routes)) await assert.rejects(route(), message, name);
    await new Promise((resolve) => setTimeout(resolve, 50));
    assert.deepEqual(unhandled, []);
  } finally {
    process.off("unhandledRejection", listener);
    await rm(dir, { recursive: true, force: true });
  }
}

test("a column path in a row group that the schema does not have is refused", async () => {
  // The row group comes after the schema, so the last "other" is the row group's.
  const bytes = damagedFile(0, (footer) => void footer.write("Other", footer.lastIndexOf("other")));
  await refusedEverywhere(bytes, /damaged Parquet file: row group 0 has a column "Other", which is not in the schema/);
});

test("the same column twice in one row group is refused", async () => {
  const bytes = damagedFile(1, (footer) => void footer.write("first", footer.lastIndexOf("other")));
  await refusedEverywhere(bytes, /damaged Parquet file: row group 0 has the column "first" more than once/);
});

test("a negative page offset is refused", async () => {
  const bytes = damagedFile(0, (footer, metadata) => {
    changeNumber(footer, offsetOfOther(metadata), (at) => void (footer[at]! |= 1)); // zigzag: odd numbers are negative
  });
  assert.ok(offsetOfOther(parquetMetadata(new Uint8Array(bytes).buffer)) < 0n);
  await refusedEverywhere(bytes, /damaged Parquet file: row group 0 has the column "other" outside the file/);
});

test("a page offset past the end of the file is refused", async () => {
  const bytes = damagedFile(0, (footer, metadata) => {
    changeNumber(footer, offsetOfOther(metadata), (at) => void (footer[at + 1] = 0x7f));
  });
  assert.ok(offsetOfOther(parquetMetadata(new Uint8Array(bytes).buffer)) > BigInt(bytes.length));
  await refusedEverywhere(bytes, /damaged Parquet file: row group 0 has the column "other" outside the file/);
});

test("a flat column with another number of values than the row group has rows is refused", async () => {
  const bytes = damagedFile(0, (footer, metadata) => {
    assert.equal(metadata.row_groups[0]!.num_rows, 40n);
    const other = footer.subarray(footer.lastIndexOf("other"));
    other[other.indexOf(80)] = 82; // 40 and 41 in zigzag
  });
  assert.equal(parquetMetadata(new Uint8Array(bytes).buffer).row_groups[0]!.columns[1]!.meta_data!.num_values, 41n);
  await refusedEverywhere(bytes, /damaged Parquet file: row group 0 has another number of values in the column "other" than it has rows/);
});

test("a summary file, whose columns are in other files, is refused for that reason", async () => {
  const path = fileURLToPath(new URL("summary.parquet", FIXTURES_DIR));
  for (const read of [readParquet, scanParquet, async (p: string) => (await scanParquetLazy(p)).collectAsync()]) {
    await assert.rejects(read(path), /parquet file_path not supported/);
  }
});
