/**
 * DATE, nanosecond TIMESTAMP and UINT_64 columns (issue #174): read as frame-arrow's date32 (day count),
 * timestamp_ns and uint64 (bigint), and written back as the same Parquet types. pyarrow is the oracle in
 * both directions; it also proves the values at the ends of each range.
 */
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import {
  DateDay,
  Field,
  List,
  Struct,
  Table,
  TimestampMicrosecond,
  TimestampMillisecond,
  TimestampNanosecond,
  Uint64,
  vectorFromArray,
} from "apache-arrow";
import type { SchemaElement } from "hyparquet";
import { col, Frame } from "@johnhenry/math-plus-frame-arrow";
import { readParquet, UnsupportedParquetTypeError, writeParquet } from "../src/index.ts";
import { mapLeafElement } from "../src/schema.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson } from "./helpers.ts";

const MAX_U64 = 18446744073709551615n;
const DAY = 19783; // 2024-03-01
const NS = 1700000000123456789n;
const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };

const COLUMNS: Record<string, unknown[]> = {
  d: [DAY, null, -1, 0],
  ns: [NS, null, -1n, 0n],
  ns_utc: [-(2n ** 63n), null, 2n ** 63n - 1n, 5n],
  u: [MAX_U64, null, 0n, 2n ** 63n],
  dl: [[DAY, null], null, [], [-1]],
  s: [{ d: DAY, ns: NS, u: MAX_U64 }, null, { d: null, ns: -1n, u: null }, { d: 1, ns: null, u: 0n }],
};
const DTYPES = ["date32", "timestamp_ns", "timestamp_ns", "uint64", "list", "struct"];

const columnsOf = (frame: Frame): Record<string, unknown[]> =>
  Object.fromEntries(frame.columns.map((c) => [c, frame.getSeries(c).toArray()]));

async function withDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "frame-parquet-174-"));
  try {
    await fn(dir);
  } finally {
    rmSync(dir, { recursive: true });
  }
}

/** The sample columns, written by pyarrow. */
function writeWithPyarrow(path: string, options = ""): void {
  runPyarrowJson(`
import datetime, json
import pyarrow as pa, pyarrow.parquet as pq
D = lambda n: None if n is None else datetime.date(1970, 1, 1) + datetime.timedelta(days=n)
t = pa.table({
  "d": pa.array([D(${DAY}), None, D(-1), D(0)], pa.date32()),
  "ns": pa.array([${NS}, None, -1, 0], pa.timestamp("ns")),
  "ns_utc": pa.array([-2**63, None, 2**63 - 1, 5], pa.timestamp("ns", tz="UTC")),
  "u": pa.array([2**64 - 1, None, 0, 2**63], pa.uint64()),
  "dl": pa.array([[D(${DAY}), None], None, [], [D(-1)]], pa.list_(pa.date32())),
  "s": pa.array([{"d": D(${DAY}), "ns": ${NS}, "u": 2**64 - 1}, None, {"d": None, "ns": -1, "u": None}, {"d": D(1), "ns": None, "u": 0}],
                pa.struct([("d", pa.date32()), ("ns", pa.timestamp("ns")), ("u", pa.uint64())])),
})
pq.write_table(t, ${JSON.stringify(path)}${options})
print(json.dumps(True))
`);
}

test("schema mapping: legacy and logical annotations map to the new dtypes, TIME/DECIMAL/INT96 still throw", () => {
  const map = (e: Partial<SchemaElement>) => mapLeafElement({ name: "c", ...e } as SchemaElement);
  assert.equal(map({ type: "INT32", converted_type: "DATE" }).dtype, "date32");
  assert.equal(map({ type: "INT32", logical_type: { type: "DATE" } }).dtype, "date32");
  assert.equal(map({ type: "INT64", converted_type: "UINT_64" }).dtype, "uint64");
  assert.equal(map({ type: "INT64", logical_type: { type: "INTEGER", bitWidth: 64, isSigned: false } }).dtype, "uint64");
  assert.equal(map({ type: "INT64", logical_type: { type: "INTEGER", bitWidth: 64, isSigned: true } }).dtype, "int64");
  assert.deepEqual(map({ type: "INT64", logical_type: { type: "TIMESTAMP", unit: "NANOS", isAdjustedToUTC: true } }), {
    dtype: "timestamp_ns",
    timezone: "UTC",
  });
  assert.equal(map({ type: "INT64", logical_type: { type: "TIMESTAMP", unit: "NANOS", isAdjustedToUTC: false } }).timezone, null);
  assert.throws(() => map({ type: "INT32", converted_type: "TIME_MILLIS" }), UnsupportedParquetTypeError);
  assert.throws(() => map({ type: "INT32", converted_type: "DECIMAL" }), UnsupportedParquetTypeError);
  assert.throws(() => map({ type: "INT64", converted_type: "TIME_MICROS" }), UnsupportedParquetTypeError);
  assert.throws(() => map({ type: "INT96" }), UnsupportedParquetTypeError);
});

test("write then read: every value, null and nested null is kept, for each codec", async () => {
  const list = buildVector(COLUMNS.dl as unknown[], new List(new Field("item", new DateDay(), true)));
  const frame = Frame.fromArrow(
    new Table({
      d: buildVector(COLUMNS.d as unknown[], new DateDay()),
      ns: buildVector(COLUMNS.ns as unknown[], new TimestampNanosecond(null)),
      ns_utc: buildVector(COLUMNS.ns_utc as unknown[], new TimestampNanosecond("America/Los_Angeles")),
      u: buildVector(COLUMNS.u as unknown[], new Uint64()),
      dl: list,
    } as never),
  );
  const flat = frame.select("d", "ns", "ns_utc", "u");
  await withDir(async (dir) => {
    for (const compression of ["snappy", "zstd", "uncompressed"] as const) {
      // `flat` takes the writer's flat-override path, `frame` its hand-built nested schema
      for (const [name, f] of [["flat", flat], ["nested", frame]] as const) {
        const path = join(dir, `${name}-${compression}.parquet`);
        await writeParquet(f, path, { compression });
        const back = await readParquet(path);
        assert.deepEqual(columnsOf(back), columnsOf(f), `${name} ${compression}`);
        assert.deepEqual(back.schema.map((c) => c.dtype), f.schema.map((c) => c.dtype));
        // Parquet stores only "adjusted to UTC or not": naive stays naive, any timezone comes back as UTC
        assert.deepEqual(back.schema.slice(1, 3).map((c) => c.timezone), [null, "UTC"]);
      }
    }
  });
});

test("filters compare in the stored unit, including the row-group skipping done from footer statistics", async () => {
  const n = 400;
  const frame = Frame.fromArrow(
    new Table({
      d: buildVector(Array.from({ length: n }, (_, i) => i - 200), new DateDay()),
      ns: buildVector(Array.from({ length: n }, (_, i) => NS + BigInt(i)), new TimestampNanosecond(null)),
      u: vectorFromArray(Array.from({ length: n }, (_, i) => 2n ** 63n - 200n + BigInt(i)), new Uint64()),
    }),
  );
  await withDir(async (dir) => {
    const path = join(dir, "groups.parquet");
    await writeParquet(frame, path, { rowGroupSize: 50 });
    const read = async (filter: Record<string, unknown>) => (await readParquet(path, { filter: filter as never })).getSeries("d").toArray();
    assert.deepEqual(await read({ d: { $gte: -2, $lt: 1 } }), [-2, -1, 0]);
    assert.deepEqual(await read({ ns: { $gt: NS + 397n } }), [198, 199]);
    // straddles 2^63, where a signed comparison would order the row groups wrongly
    assert.deepEqual(await read({ u: { $gte: 2n ** 63n - 1n, $lte: 2n ** 63n } }), [-1, 0]);
  });
});

test("pyarrow oracle: pyarrow-written files read as the stored values", oracle, async () => {
  await withDir(async (dir) => {
    for (const [name, options] of [
      ["default", ""],
      ["v1", ', version="2.6", data_page_version="1.0", use_dictionary=False'],
      ["v2", ', version="2.6", data_page_version="2.0", compression="zstd"'],
      ["delta", ', use_dictionary=False, column_encoding={"d": "DELTA_BINARY_PACKED", "ns": "DELTA_BINARY_PACKED", "u": "DELTA_BINARY_PACKED"}'],
    ] as const) {
      const path = join(dir, `${name}.parquet`);
      writeWithPyarrow(path, options);
      const frame = await readParquet(path);
      assert.deepEqual(frame.schema.map((f) => f.dtype), DTYPES, name);
      assert.deepEqual(frame.schema.slice(1, 3).map((f) => f.timezone), [null, "UTC"], name);
      assert.deepEqual(columnsOf(frame), COLUMNS, name);
      assert.deepEqual(await readParquet(path, { columns: ["d"], filter: { d: { $eq: DAY } } }).then((f) => f.toRows()), [{ d: DAY }], name);
      const first = frame.filter(col("d").eq(DAY)).select("s").toRows()[0];
      assert.deepEqual(first, { s: (COLUMNS.s as unknown[])[0] }, name);
    }
  });
});

test("pyarrow oracle: files written here have the right types and values", oracle, async () => {
  await withDir(async (dir) => {
    const source = join(dir, "py.parquet");
    const path = join(dir, "js.parquet");
    writeWithPyarrow(source);
    await writeParquet(await readParquet(source), path);
    const got = runPyarrowJson(`
import datetime, json
import pyarrow as pa, pyarrow.parquet as pq
t = pq.read_table(${JSON.stringify(path)})
t.validate(full=True)
src = pq.read_table(${JSON.stringify(source)})
def plain(v):
  if isinstance(v, dict): return {k: plain(x) for k, x in v.items()}
  if isinstance(v, list): return [plain(x) for x in v]
  if v is None: return None
  return v.isoformat() if isinstance(v, datetime.date) and not hasattr(v, "nanosecond") else str(getattr(v, "value", v))
ints = lambda c: [None if v is None else str(v) for v in c.cast(pa.int64()).to_pylist()]
print(json.dumps({
  "types": [str(x.type) for x in t.schema],
  "same": [t[c].combine_chunks().equals(src[c].combine_chunks()) for c in ["d", "ns", "ns_utc", "u"]],
  "nested": [plain(t["dl"].to_pylist()), t["dl"].to_pylist() == src["dl"].to_pylist(), t["s"].combine_chunks().field("ns").cast(pa.int64()).to_pylist()[0] == ${NS}],
  "d": plain(t["d"].to_pylist()), "ns": ints(t["ns"]), "u": plain(t["u"].to_pylist()),
}))
`) as Record<string, unknown>;
    assert.deepEqual(got.types, [
      "date32[day]",
      "timestamp[ns]",
      "timestamp[ns, tz=UTC]",
      "uint64",
      "list<element: date32[day]>",
      "struct<d: date32[day], ns: timestamp[ns], u: uint64>",
    ]);
    assert.deepEqual(got.same, [true, true, true, true]);
    assert.deepEqual(got.nested, [[["2024-03-01", null], null, [], ["1969-12-31"]], true, true]);
    assert.deepEqual(got.d, ["2024-03-01", null, "1969-12-31", "1970-01-01"]);
    assert.deepEqual(got.ns, [String(NS), null, "-1", "0"]);
    assert.deepEqual(got.u, [String(MAX_U64), null, "0", String(2n ** 63n)]);
  });
});

// ---- timestamps inside a list or struct (issue #205) -------------------------------------------------

const US = 1700000000123456n;
const NESTED = {
  l: [[US, null], null, [], [-1n, 2n ** 62n + 1n]],
  s: [{ ms: 1700000000123n, us: US }, null, { ms: null, us: -1n }, { ms: 0n, us: 2n ** 62n + 1n }],
};
const nestedTimestamps = () =>
  Frame.fromArrow(
    new Table({
      l: buildVector(NESTED.l, new List(new Field("item", new TimestampMicrosecond("UTC"), true))),
      s: buildVector(
        NESTED.s,
        new Struct([new Field("ms", new TimestampMillisecond("UTC"), true), new Field("us", new TimestampMicrosecond("UTC"), true)]),
      ),
    } as never),
  );

test("a timestamp_ms/us in a list or struct is written and read as its exact bigint", async () => {
  assert.deepEqual(columnsOf(nestedTimestamps()), NESTED);
  await withDir(async (dir) => {
    const path = join(dir, "nested.parquet");
    await writeParquet(nestedTimestamps(), path); // threw: the cells were numbers
    assert.deepEqual(columnsOf(await readParquet(path)), NESTED);
  });
});

test("pyarrow oracle: nested millisecond and microsecond timestamps in both directions", oracle, async () => {
  await withDir(async (dir) => {
    const ours = join(dir, "ours.parquet");
    const theirs = join(dir, "theirs.parquet");
    await writeParquet(nestedTimestamps(), ours);
    const got = runPyarrowJson(`
import json, pyarrow as pa, pyarrow.parquet as pq
BIG = 2**62 + 1
def ts(unit, vs): return pa.array(vs, pa.int64()).cast(pa.timestamp(unit, tz="UTC"))
us = lambda vs: ts("us", vs)
l = pa.ListArray.from_arrays(pa.array([0, None, 2, 2, 4], pa.int32()), us([${US}, None, -1, BIG]))
s = pa.StructArray.from_arrays([ts("ms", [1700000000123, None, None, 0]), us([${US}, None, -1, BIG])], names=["ms", "us"], mask=pa.array([False, True, False, False]))
t = pa.table({"l": l, "s": s})
pq.write_table(t, ${JSON.stringify(theirs)})
o = pq.read_table(${JSON.stringify(ours)})
o.validate(full=True)
print(json.dumps([o["l"].combine_chunks().equals(t["l"].combine_chunks().cast(o["l"].type)), o["s"].combine_chunks().equals(t["s"].combine_chunks()), [str(f.type) for f in o.schema]]))
`) as unknown[];
    assert.deepEqual(got.slice(0, 2), [true, true]);
    assert.deepEqual(got[2], ["list<element: timestamp[us, tz=UTC]>", "struct<ms: timestamp[ms, tz=UTC], us: timestamp[us, tz=UTC]>"]);
    assert.deepEqual(columnsOf(await readParquet(theirs)), NESTED);
  });
});
