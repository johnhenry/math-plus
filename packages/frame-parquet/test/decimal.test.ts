/**
 * Parquet DECIMAL columns (issue #174): read as exact decimal text, whatever physical type stores them, and written
 * back as DECIMAL. pyarrow is the oracle in both directions.
 */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, Decimal, Field, Int32, List, Map_, Struct, Table, Utf8 } from "apache-arrow";
import { asyncBufferFromFile, parquetMetadataAsync, type SchemaElement } from "hyparquet";
import { parquetWriteBuffer } from "hyparquet-writer";
import { Frame, lit } from "@johnhenry/math-plus-frame-arrow";
import { mapLeafElement, readParquet, scanParquetLazy, UnsupportedParquetTypeError, writeParquet } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };
const dec = (precision: number, scale: number): DataType => new Decimal(scale, precision, 128);
const NINES = 10n ** 38n - 1n;

/** The columns as frame-parquet's buildVector takes them (unscaled integers) and as they must read. */
const TYPES: Record<string, DataType> = {
  price: dec(10, 2),
  big: dec(38, 0),
  list: new List(new Field("item", dec(5, 1), true)),
  row: new Struct([new Field("d", dec(20, 3), true), new Field("n", new Int32(), true)]),
  map: new Map_(new Field("entries", new Struct([new Field("key", new Utf8(), false), new Field("value", dec(4, 2), true)]), false) as never) as never,
};
const UNSCALED: Record<string, unknown[]> = {
  price: [110n, null, -5n, 1000n],
  big: [NINES, null, -NINES, 0n],
  list: [[15n, null], null, [], [-1n]],
  row: [{ d: 1000n, n: 1 }, null, { d: null, n: 2 }, { d: -12345678901234567891n, n: null }],
  map: [[["a", 125n], ["b", null]], null, [], [["", -1n]]],
};
const ROWS: Record<string, unknown[]> = {
  price: ["1.10", null, "-0.05", "10.00"],
  big: [String(NINES), null, `-${NINES}`, "0"],
  list: [["1.5", null], null, [], ["-0.1"]],
  row: [{ d: "1.000", n: 1 }, null, { d: null, n: 2 }, { d: "-12345678901234567.891", n: null }],
  map: [[["a", "1.25"], ["b", null]], null, [], [["", "-0.01"]]],
};
const NAMES = Object.keys(TYPES);
const repeat = (rows: unknown[], times: number): unknown[] => Array.from({ length: times }, () => rows).flat();
const sample = (times = 1): Frame =>
  Frame.fromArrow(new Table(Object.fromEntries(NAMES.map((k) => [k, buildVector(repeat(UNSCALED[k] as unknown[], times), TYPES[k] as DataType)])) as never));
const cells = (frame: Frame): Record<string, unknown[]> => Object.fromEntries(frame.columns.map((c) => [c, frame.getSeries(c).toArray()]));

async function withDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-decimal-"));
  try {
    await fn(dir);
  } finally {
    rmSync(dir, { recursive: true });
  }
}

test("decimals round-trip exactly, at every nesting level", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "d.parquet");
    await writeParquet(sample(), path);
    const read = await readParquet(path);
    assert.deepEqual(cells(read), ROWS);
    assert.deepEqual([read.schema[0]?.precision, read.schema[0]?.scale], [10, 2]);
    assert.deepEqual(cells(await (await scanParquetLazy(path)).select("price").collectAsync()), { price: ROWS.price });
    await writeParquet(sample(500), path, { rowGroupSize: 300, compression: "zstd" });
    assert.deepEqual(cells(await readParquet(path)), Object.fromEntries(NAMES.map((n) => [n, repeat(ROWS[n] as unknown[], 500)])));
    for (const rows of [[], [null]]) {
      await writeParquet(Frame.fromArrow(new Table({ price: buildVector(rows, dec(10, 2)) })), path);
      assert.deepEqual(cells(await readParquet(path)), { price: rows });
    }
  });
});

test("the file has both DECIMAL annotations and no byte-ordered minimum and maximum", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "d.parquet");
    await writeParquet(sample().withColumns({ i: lit(1) }), path);
    const metadata = await parquetMetadataAsync(await asyncBufferFromFile(path));
    const element = metadata.schema.find((e) => e.name === "price");
    assert.deepEqual([element?.converted_type, element?.logical_type?.type, element?.precision, element?.scale], ["DECIMAL", "DECIMAL", 10, 2]);
    const statistics = (name: string) => metadata.row_groups[0]?.columns.find((c) => c.meta_data?.path_in_schema[0] === name)?.meta_data?.statistics;
    assert.deepEqual([statistics("price")?.min_value, statistics("price")?.max_value, statistics("price")?.null_count], [undefined, undefined, 1n]);
    assert.equal(statistics("i")?.min_value, 1);
  });
});

test("filter: refused on a decimal column, read or not, and usable on the other columns", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "f.parquet");
    await writeParquet(sample().withColumns({ i: lit(1) }), path);
    await assert.rejects(readParquet(path, { filter: { price: { $gt: 1 } } }), /`filter` cannot be used on "price", which holds a decimal; read the column and use the Frame's own `filter` instead/);
    assert.equal((await readParquet(path, { filter: { i: { $eq: 1 } } })).length, 4);
    // hyparquet compares a decimal as a rounded number: -0.0026 did not equal the -0.0026 in the file
    for (const filter of [{ price: { $gt: 1 } }, { price: { $eq: -0.0026 } }, { $or: [{ i: 1 }, { $nor: [{ price: 1 }] }] }] as never[]) {
      await assert.rejects(readParquet(path, { columns: ["i"], filter }), /`filter` cannot be used on "price", which holds a decimal; .*use the Frame's own `filter`/);
    }
    const [s, x] = [new Field("x", dec(10, 2), true), new Field("i", new Int32(), true)];
    await writeParquet(Frame.fromArrow(new Table({ id: buildVector([1, 2], new Int32()), s: buildVector([{ x: 110n, i: 1 }, { x: null, i: 2 }], new Struct([s, x])) })), path);
    await assert.rejects(readParquet(path, { columns: ["id"], filter: { "s.x": { $eq: 1.1 } } }), /`filter` cannot be used on "s.x", which holds a decimal; .*filter the result of `toRows\(\)`/);
    await assert.rejects(readParquet(path, { filter: { "s.x": { $eq: 1.1 } } }), /`filter` cannot be used on "s", which holds a decimal; .*filter the result of `toRows\(\)`/);
    assert.deepEqual(cells(await readParquet(path, { columns: ["id"], filter: { "s.i": { $eq: 2 } } })), { id: [2] });
  });
});

test("DECIMAL mapping: up to 38 digits; wider ones and BYTE_ARRAY are refused", () => {
  const map = (e: Partial<SchemaElement>) => mapLeafElement({ name: "d", converted_type: "DECIMAL", precision: 9, scale: 2, ...e } as SchemaElement);
  for (const type of ["INT32", "INT64", "FIXED_LEN_BYTE_ARRAY"] as const) assert.deepEqual(map({ type }), { dtype: "decimal128", precision: 9, scale: 2 });
  for (const e of [{ type: "FIXED_LEN_BYTE_ARRAY", precision: 39 }, { type: "INT32", scale: 10 }, { type: "BYTE_ARRAY" }] as const) {
    assert.throws(() => map(e), UnsupportedParquetTypeError);
  }
});

test("a map with decimal keys round-trips", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "k.parquet");
    const entry = new Struct([new Field("key", dec(5, 2), false), new Field("value", dec(5, 1), true)]);
    const type = new Map_(new Field("entries", entry, false) as never) as unknown as DataType;
    await writeParquet(Frame.fromArrow(new Table({ m: buildVector([[[110n, 15n], [-5n, null]], null, []], type) })), path);
    assert.deepEqual(cells(await readParquet(path)), { m: [[["1.10", "1.5"], ["-0.05", null]], null, []] });
  });
});

test("a DECIMAL in INT32 or INT64 with only the logical annotation reads as a decimal", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "l.parquet");
    const element = (name: string, type: "INT32" | "INT64"): SchemaElement =>
      ({ name, type, repetition_type: "OPTIONAL", logical_type: { type: "DECIMAL", precision: 9, scale: 2 } }) as SchemaElement;
    const schema = [{ name: "root", num_children: 2 }, element("i", "INT32"), element("l", "INT64")];
    const columnData = [{ name: "i", data: [110, null, -5] }, { name: "l", data: [110n, null, -5n] }];
    writeFileSync(path, new Uint8Array(parquetWriteBuffer({ schema, columnData })));
    const read = await readParquet(path);
    assert.deepEqual(cells(read), { i: ["1.10", null, "-0.05"], l: ["1.10", null, "-0.05"] });
    assert.deepEqual(read.schema.map((f) => [f.dtype, f.precision, f.scale]), [["decimal128", 9, 2], ["decimal128", 9, 2]]);
  });
});

test("a DECIMAL value with more digits than the column declares is refused with the column's name", async () => {
  await withDir(async (dir) => {
    const path = join(dir, "w.parquet");
    const bytes = (unscaled: bigint) => Uint8Array.from({ length: 20 }, (_, i) => Number(BigInt.asUintN(8, unscaled >> BigInt(8 * (19 - i)))));
    const write = (type: Partial<SchemaElement>, precision: number, data: unknown[]) => {
      const element = { name: "wide", repetition_type: "OPTIONAL", logical_type: { type: "DECIMAL", precision, scale: 0 }, ...type } as SchemaElement;
      writeFileSync(path, new Uint8Array(parquetWriteBuffer({ schema: [{ name: "root", num_children: 1 }, element], columnData: [{ name: "wide", data }] } as never)));
    };
    const wide = { type: "FIXED_LEN_BYTE_ARRAY", type_length: 20 } as const;
    write(wide, 38, [bytes(NINES), bytes(-NINES), null]);
    assert.deepEqual(cells(await readParquet(path)), { wide: [String(NINES), `-${NINES}`, null] });
    for (const value of [NINES + 1n, -NINES - 1n, 2n ** 140n]) {
      write(wide, 38, [bytes(1n), bytes(value)]);
      await assert.rejects(readParquet(path), /column "wide": a value does not fit in DECIMAL\(38, 0\)/);
    }
    write({ type: "INT32" }, 3, [1000]);
    await assert.rejects(readParquet(path), /column "wide": a value does not fit in DECIMAL\(3, 0\)/);
  });
});

test("pyarrow oracle: decimals in both directions, stored as INT32, INT64 and bytes", oracle, async () => {
  await withDir(async (dir) => {
    const at = (name: string) => join(dir, name);
    await writeParquet(sample(), at("ours.parquet"));
    await writeParquet(sample(700), at("many.parquet"), { rowGroupSize: 999 });
    const result = runPyarrowJson(`
import json
from decimal import Decimal as D
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
d, at = pa.decimal128, lambda n: ${JSON.stringify(dir)} + "/" + n
t = pa.table({
  "price": pa.array([D("1.10"), None, D("-0.05"), D("10.00")], d(10, 2)),
  "big": pa.array([D("${NINES}"), None, D("-${NINES}"), D(0)], d(38, 0)),
  "list": pa.array([[D("1.5"), None], None, [], [D("-0.1")]], pa.list_(d(5, 1))),
  "row": pa.array([{"d": D("1.000"), "n": 1}, None, {"d": None, "n": 2}, {"d": D("-12345678901234567.891"), "n": None}], pa.struct([("d", d(20, 3)), ("n", pa.int32())])),
  "map": pa.array([[("a", D("1.25")), ("b", None)], None, [], [("", D("-0.01"))]], pa.map_(pa.string(), d(4, 2))),
})
pq.write_table(t, at("bytes.parquet"), row_group_size=3)
k = pa.table({"m": pa.array([[(D("1.10"), D("1.5")), (D("-0.05"), None)], None, []], pa.map_(d(5, 2), d(5, 1)))})
pq.write_table(k, at("keys-bytes.parquet"))
pq.write_table(k, at("keys-ints.parquet"), store_decimal_as_integer=True)
pq.write_table(t, at("ints.parquet"), store_decimal_as_integer=True)
ref = pq.read_table(at("bytes.parquet")) # the types as pyarrow reads them from its own file
def same(path, want):
  got = pq.read_table(path)
  got.validate(full=True)
  return [got[c].type == ref[c].type and got[c].to_pylist() == want[c].to_pylist() for c in want.column_names]
# a pushed-down predicate finds the negative values
low = pq.read_table(at("many.parquet"), filters=[("price", "<", D("0"))]).num_rows
print(json.dumps([same(at("ours.parquet"), t), same(at("many.parquet"), pa.concat_tables([t] * 700)), low]))
`);
    assert.deepEqual(result, [NAMES.map(() => true), NAMES.map(() => true), 700]);
    assert.deepEqual(cells(await readParquet(at("bytes.parquet"))), ROWS);
    assert.deepEqual(cells(await readParquet(at("ints.parquet"))), ROWS);
    for (const file of ["keys-bytes.parquet", "keys-ints.parquet"]) {
      assert.deepEqual(cells(await readParquet(at(file))), { m: [[["1.10", "1.5"], ["-0.05", null]], null, []] }, file);
    }
  });
});
