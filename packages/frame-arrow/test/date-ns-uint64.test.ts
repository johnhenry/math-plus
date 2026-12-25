/**
 * The three dtypes added to the frozen v1 list by issue #174: date32 (a cell is the stored day count),
 * timestamp_ns (exact bigint nanoseconds) and uint64 (bigint). Values are checked against pyarrow in both
 * directions, at the edges of each type's range and one nesting level down.
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import {
  type DataType,
  DateMillisecond,
  Field,
  Float64,
  Int32,
  Int64,
  List,
  makeData,
  Struct,
  Table,
  TimestampMicrosecond,
  TimestampMillisecond,
  TimestampNanosecond,
  TimestampSecond,
  Uint64,
  Utf8,
  Vector,
  vectorFromArray,
} from "apache-arrow";
import { col, fn, Frame, lit, Series, UnsupportedTypeError } from "../src/index.ts";
import { timestampExactAt } from "../src/access.ts";
import { arrowTypeFor, describeField, dtypeLabel } from "../src/dtype.ts";
import { buildVector } from "../src/vector-build.ts";
import { dateVector, PYARROW_SKIP_REASON, PYTHON, runPyarrowJson, timestampVector } from "./helpers.ts";

const MAX_U64 = 18446744073709551615n;
const DAY = 19783; // 2024-03-01
const NS = 1700000000123456789n;
const oracle = { skip: PYTHON ? false : PYARROW_SKIP_REASON } as { skip?: string | boolean };

function sample(): Frame {
  return Frame.fromArrow(
    new Table({
      d: dateVector([DAY, null, -1, 0]),
      ns: timestampVector([NS, null, -1n, 0n], new TimestampNanosecond("UTC")),
      u: vectorFromArray([MAX_U64, null, 0n, 2n ** 63n], new Uint64()),
    }),
  );
}

const COLUMNS = {
  d: [DAY, null, -1, 0],
  ns: [NS, null, -1n, 0n],
  u: [MAX_U64, null, 0n, 2n ** 63n],
};
const columnsOf = (frame: Frame): Record<string, unknown[]> =>
  Object.fromEntries(frame.columns.map((c) => [c, frame.getSeries(c).toArray()]));

// ---- schema and cells ------------------------------------------------------------------------------

test("the new types are described, labelled and rebuilt from their dtype tag", () => {
  const frame = sample();
  assert.deepEqual(frame.schema.map((f) => f.dtype), ["date32", "timestamp_ns", "uint64"]);
  assert.equal(frame.schema[1]?.timezone, "UTC");
  assert.deepEqual(frame.schema.map(dtypeLabel), ["date32", "timestamp[ns, UTC]", "uint64"]);
  for (const dtype of ["date32", "timestamp_ns", "uint64"] as const) {
    assert.equal(describeField(new Field("x", arrowTypeFor(dtype), true)).dtype, dtype);
  }
});

test("a date32 cell is the stored day count, timestamp_ns and uint64 cells are exact bigints", () => {
  const frame = sample();
  assert.deepEqual(columnsOf(frame), COLUMNS);
  assert.deepEqual(frame.toRows()[0], { d: DAY, ns: NS, u: MAX_U64 });
  const edges = Frame.fromArrow(new Table({ d: dateVector([-2147483648, 2147483647]) }));
  assert.deepEqual(edges.getSeries("d").toArray(), [-2147483648, 2147483647]);
});

test("toDates() gives the UTC midnight of a date32 day; other columns still refuse", () => {
  const frame = sample();
  assert.deepEqual(
    frame.getSeries("d").toDates().map((d) => d?.toISOString() ?? null),
    ["2024-03-01T00:00:00.000Z", null, "1969-12-31T00:00:00.000Z", "1970-01-01T00:00:00.000Z"],
  );
  assert.throws(() => frame.getSeries("u").toDates(), /not a timestamp or date32 column/);
});

test("date64, second timestamps and list<list<list>> are still refused by name", () => {
  const date64 = new Vector([makeData({ type: new DateMillisecond(), length: 1, nullCount: 0, data: new BigInt64Array(1) })]);
  const seconds = timestampVector([1n], new TimestampSecond(null));
  assert.throws(() => Frame.fromArrow(new Table({ d64: date64 })).schema, UnsupportedTypeError);
  assert.throws(() => Frame.fromArrow(new Table({ s: seconds })).schema, UnsupportedTypeError);
  const inner = new List(new Field("item", new Float64(), true));
  const nested = new List(new Field("item", new List(new Field("item", inner, true)), true));
  assert.throws(() => describeField(new Field("x", nested, true)), UnsupportedTypeError);
});

// ---- every path that rebuilds a column ---------------------------------------------------------------

test("filter, sort, fillNull, unique, valueCounts, concat and IPC keep the values exact", () => {
  const frame = sample();
  assert.deepEqual(columnsOf(frame.filter(col("d").lte(DAY)).collect()), {
    d: [DAY, -1, 0],
    ns: [NS, -1n, 0n],
    u: [MAX_U64, 0n, 2n ** 63n],
  });
  assert.deepEqual(frame.sortBy("d").getSeries("d").toArray(), [-1, 0, DAY, null]);
  assert.deepEqual(frame.sortBy("u").getSeries("u").toArray(), [0n, 2n ** 63n, MAX_U64, null]);
  assert.deepEqual(frame.fillNull({ d: 7, ns: 8n, u: 9n }).toRows()[1], { d: 7, ns: 8n, u: 9n });
  assert.deepEqual(columnsOf(Frame.fromIPC(frame.toIPC())), COLUMNS);
  const doubled = frame.concat(frame);
  assert.equal(doubled.length, 8);
  assert.deepEqual(doubled.getSeries("d").toArray().slice(4), COLUMNS.d); // second chunk
  assert.deepEqual(doubled.getSeries("d").unique().toArray(), COLUMNS.d);
  assert.deepEqual(doubled.getSeries("u").valueCounts().toRows()[0], { value: MAX_U64, count: 2n });
  assert.deepEqual(frame.slice(2, 4).getSeries("d").toArray(), [-1, 0]);
});

test("nanosecond values that round to the same millisecond float stay distinct in sort, group and join keys", () => {
  const near = [NS + 1n, NS, NS + 2n];
  assert.equal(new Set(near.map((v) => Number(v) / 1e6)).size, 1, "these three are one value as a float");
  const left = Frame.fromArrow(
    new Table({ ns: timestampVector(near, new TimestampNanosecond(null)), v: vectorFromArray([1, 0, 2], new Int32()) }),
  );
  assert.deepEqual(left.sortBy("ns").getSeries("v").toArray(), [0, 1, 2]);
  const groups = left.groupBy("ns").aggregate({ n: fn.count() }).toRows();
  assert.deepEqual(groups.map((r) => [r.ns, r.n]), near.map((v) => [v, 1n]));
  const right = Frame.fromArrow(
    new Table({ ns: timestampVector([NS], new TimestampNanosecond(null)), w: vectorFromArray(["hit"], new Utf8()) }),
  );
  assert.deepEqual(left.join(right, { on: "ns" }).toRows(), [{ ns: NS, v: 0, w: "hit" }]);
  // units may differ: the same instant matches
  const micros = Frame.fromArrow(new Table({ ns: timestampVector([-2n, 5n], new TimestampMicrosecond(null)) }));
  const nanos = Frame.fromArrow(new Table({ ns: timestampVector([-2000n, 5001n, null], new TimestampNanosecond(null)) }));
  assert.deepEqual(nanos.join(micros, { on: "ns" }).getSeries("ns").toArray(), [-2000n]);
});

test("unique() and valueCounts() work on a list or struct that holds a bigint", () => {
  const type = new List(new Field("item", new TimestampMicrosecond(null), true));
  const frame = Frame.fromArrow(new Table({ l: buildVector([[1n, null], null, [1n, null], [2n ** 62n + 1n]], type) }));
  assert.deepEqual(frame.getSeries("l").unique().toArray(), [[1n, null], null, [2n ** 62n + 1n]]);
  assert.deepEqual(frame.getSeries("l").valueCounts().toRows()[0], { value: [1n, null], count: 2n });
});

test("sortBy orders a timestamp_us by its exact value", () => {
  const near = [2n ** 62n + 1n, 2n ** 62n, 2n ** 62n + 2n]; // one value as epoch milliseconds
  const frame = Frame.fromArrow(
    new Table({ t: timestampVector(near, new TimestampMicrosecond(null)), v: vectorFromArray([1, 0, 2], new Int32()) }),
  );
  assert.deepEqual(frame.sortBy("t").getSeries("v").toArray(), [0, 1, 2]);
});

test("date32 and uint64 work as group and join keys", () => {
  const frame = sample();
  const twice = frame.concat(frame);
  assert.deepEqual(
    twice.groupBy("d").aggregate({ n: fn.count() }).toRows(),
    COLUMNS.d.map((d) => ({ d, n: 2n })),
  );
  const right = Frame.fromArrow(new Table({ u: vectorFromArray([MAX_U64 - 1n, MAX_U64], new Uint64()), hit: vectorFromArray([0, 1], new Int32()) }));
  assert.deepEqual(frame.select("u").join(right, { on: "u" }).toRows(), [{ u: MAX_U64, hit: 1 }]);
  const signed = Frame.fromArrow(new Table({ u: vectorFromArray([0n, -1n], new Int64()) }));
  assert.deepEqual(frame.select("u").join(signed, { on: "u" }).toRows(), [{ u: 0n }]);
  const days = Frame.fromArrow(new Table({ d: dateVector([-1, 5]) }));
  assert.deepEqual(frame.select("d").join(days, { on: "d" }).toRows(), [{ d: -1 }]);
});

test("one nesting level down: list and struct cells hold the same values and survive a rebuild", () => {
  const days = dateVector([DAY, null, -1]);
  const list = new Vector([
    makeData({
      type: new List(new Field("item", days.type, true)),
      length: 4,
      nullCount: 1,
      nullBitmap: new Uint8Array([0b1101]),
      valueOffsets: new Int32Array([0, 2, 2, 2, 3]),
      child: days.data[0],
    } as never),
  ]);
  const type = new Struct([
    new Field("d", days.type, true),
    new Field("ns", new TimestampNanosecond(null), true),
    new Field("name", new Utf8(), true),
  ]);
  const struct = new Vector([
    makeData({
      type,
      length: 4,
      nullCount: 1,
      nullBitmap: new Uint8Array([0b1011]),
      children: [
        dateVector([DAY, null, 9, -1]).data[0],
        timestampVector([NS, -1n, 9n, null], new TimestampNanosecond(null)).data[0],
        vectorFromArray(["a", "b", "x", null], new Utf8()).data[0],
      ],
    } as never),
  ]);
  const lists = [[DAY, null], null, [], [-1]];
  const structs = [{ d: DAY, ns: NS, name: "a" }, { d: null, ns: -1n, name: "b" }, null, { d: -1, ns: null, name: null }];
  const frame = Frame.fromArrow(new Table({ i: vectorFromArray([0, 1, 2, 3], new Int32()), list, struct } as never));
  assert.equal(frame.schema[1]?.itemDType, "date32");
  assert.deepEqual(frame.getSeries("list").toArray(), lists);
  assert.deepEqual(frame.getSeries("struct").toArray(), structs);
  // rebuilt in reverse order, sliced, chunked and through IPC
  const reversed = frame.sortBy({ column: "i", descending: true });
  assert.deepEqual(reversed.getSeries("list").toArray(), [...lists].reverse());
  assert.deepEqual(reversed.getSeries("struct").toArray(), [...structs].reverse());
  assert.deepEqual(frame.slice(1, 4).getSeries("list").toArray(), lists.slice(1));
  assert.deepEqual(frame.slice(1, 4).getSeries("struct").toArray(), structs.slice(1));
  assert.deepEqual(Frame.fromIPC(reversed.concat(frame).toIPC()).getSeries("struct").toArray(), [...[...structs].reverse(), ...structs]);
});

test("a timestamp_ms/us nested in a struct or list survives every rebuild exactly", () => {
  const us = [1700000000123456n, null, -1n, 2n ** 62n + 1n]; // the last one has no exact millisecond float
  const ms = [1700000000123n, -1n, null, 0n];
  const micros = timestampVector(us, new TimestampMicrosecond("UTC"));
  const structOf = (fields: Record<string, Vector>) =>
    new Vector([
      makeData({
        type: new Struct(Object.entries(fields).map(([name, v]) => new Field(name, v.type, true))),
        length: 4,
        nullCount: 0,
        children: Object.values(fields).map((v) => v.data[0]),
      } as never),
    ]);
  const list = new Vector([
    makeData({
      type: new List(new Field("item", micros.type, true)),
      length: 4,
      nullCount: 0,
      valueOffsets: new Int32Array([0, 1, 2, 2, 4]),
      child: micros.data[0],
    } as never),
  ]);
  const frame = Frame.fromArrow(
    new Table({
      i: vectorFromArray([0, 1, 2, 3], new Int32()),
      dated: structOf({ d: dateVector([DAY, null, -1, 0]), us: micros }),
      plain: structOf({ name: vectorFromArray(["a", "b", "c", "d"], new Utf8()), us: micros, ms: timestampVector(ms, new TimestampMillisecond(null)) }),
      list,
    } as never),
  );
  const child = (f: Frame, column: string, name: string) => {
    const v = f.toArrow().getChild(column)?.getChild(name) as Vector;
    return Array.from({ length: v.length }, (_, i) => timestampExactAt(v, i));
  };
  const rebuilds: Record<string, Frame> = {
    filter: frame.filter(col("i").gte(0)),
    sortBy: frame.sortBy("i"),
    join: frame.join(frame.select("i"), { on: "i" }),
  };
  for (const [name, rebuilt] of Object.entries(rebuilds)) {
    const out = rebuilt.collect();
    assert.deepEqual(child(out, "dated", "us"), us, name);
    assert.deepEqual(child(out, "plain", "us"), us, name);
    assert.deepEqual(child(out, "plain", "ms"), ms, name);
    for (const c of ["dated", "plain", "list"]) assert.deepEqual(out.getSeries(c).toArray(), frame.getSeries(c).toArray(), `${name} ${c}`);
    const items = (out.toArrow().getChild("list") as Vector).data[0]?.children[0]?.values as BigInt64Array;
    assert.deepEqual([items[0], items[2], items[3]], [us[0], us[2], us[3]], name);
  }
  // a nested cell reads as the stored bigint, like a column of its own (it was epoch milliseconds as a number, issue #205)
  assert.deepEqual(frame.getSeries("plain").toArray(), us.map((v, i) => ({ name: "abcd"[i], us: v, ms: ms[i] })));
  assert.deepEqual(frame.getSeries("list").toArray(), [[us[0]], [null], [], [us[2], us[3]]]);
  assert.deepEqual(frame.toRows()[3]?.dated, { d: 0, us: us[3] });
  assert.match(frame.select("plain").toCSV(), /1700000000123456/);
  // a cell in the old form (epoch milliseconds) still builds a column
  const cells = frame.slice(0, 3).getSeries("dated");
  assert.deepEqual(cells.fillNull({ d: 0, us: 0n }).toArray(), cells.toArray());
  const oldForm = buildVector([{ d: DAY, us: 1700000000123.456 }], frame.toArrow().getChild("dated")?.type as DataType);
  assert.deepEqual(new Series("s", oldForm).toArray(), [{ d: DAY, us: us[0] }]);
  // and no surviving row at all
  const none = frame.filter(lit(false)).collect();
  assert.deepEqual([none.length, none.getSeries("dated").toArray(), none.getSeries("plain").toArray(), none.getSeries("list").toArray()], [0, [], [], []]);
});

test("withColumns() copies a timestamp column exactly", () => {
  for (const type of [new TimestampMillisecond(null), new TimestampMicrosecond("UTC"), new TimestampNanosecond(null)]) {
    const frame = Frame.fromArrow(new Table({ k: timestampVector([NS, null, -1n], type) }));
    const out = frame.withColumns({ z: col("k") });
    assert.deepEqual(out.getSeries("z").toArray(), [NS, null, -1n]);
    assert.deepEqual(out.schema.map((f) => f.dtype), [out.schema[0]?.dtype, out.schema[0]?.dtype]);
  }
  assert.throws(() => sample().withColumns({ z: col("nope") }).toRows(), /no such column "nope"/);
});

// ---- expressions, casts, tensors, CSV -----------------------------------------------------------------

test("expressions see a date32 as its day count, and fn.month() reads the calendar month", () => {
  const frame = Frame.fromArrow(new Table({ d: dateVector([DAY, DAY - 1, null, -1]) }));
  const out = frame.withColumns({ next: col("d").add(1), month: fn.month(col("d")), same: col("d") });
  assert.deepEqual(out.schema.map((f) => f.dtype), ["date32", "float64", "int32", "date32"]);
  assert.deepEqual(out.toRows().map((r) => [r.next, r.month, r.same]), [
    [DAY + 1, 3, DAY],
    [DAY, 2, DAY - 1],
    [null, null, null],
    [0, 12, -1],
  ]);
  assert.deepEqual(frame.filter(col("d").eq(DAY)).getSeries("d").toArray(), [DAY]);
});

test("uint64 arithmetic and sums stay exact, and a result outside the range throws instead of wrapping", () => {
  const frame = Frame.fromArrow(new Table({ u: vectorFromArray([2n ** 63n, 1n], new Uint64()) }));
  const out = frame.withColumns({ more: col("u").add(lit(1n)), half: col("u").mul(0.5) });
  assert.deepEqual(out.schema.map((f) => f.dtype), ["uint64", "uint64", "float64"]);
  assert.deepEqual(out.getSeries("more").toArray(), [2n ** 63n + 1n, 2n]);
  assert.deepEqual(frame.withColumns({ s: fn.sum(col("u")).overAll() }).getSeries("s").toArray(), [2n ** 63n + 1n, 2n ** 63n + 1n]);
  assert.throws(() => frame.withColumns({ x: col("u").sub(lit(2n)) }).toRows(), /-1 does not fit in uint64/);
});

test("building a column from an unrepresentable value throws", () => {
  const frame = sample();
  assert.throws(() => frame.getSeries("d").fillNull(1.5), /whole number of days/);
  assert.throws(() => frame.getSeries("d").fillNull(new Date(0)), /got a Date/);
  assert.throws(() => frame.getSeries("d").fillNull(2 ** 31), /whole number of days/);
  assert.throws(() => frame.getSeries("u").fillNull(-1n), /does not fit in uint64/);
});

test("cast(): uint64 is numeric and range-checked, date32 has no casts", () => {
  const u = Frame.fromArrow(new Table({ u: vectorFromArray([5n, null], new Uint64()) })).getSeries("u");
  assert.deepEqual(u.cast("int64").toArray(), [5n, null]);
  assert.deepEqual(u.cast("float64").toArray(), [5, null]);
  assert.deepEqual(u.cast("int32").cast("uint64").toArray(), [5n, null]);
  const big = sample().getSeries("u");
  assert.throws(() => big.cast("int64"), /does not fit in int64/);
  assert.throws(() => big.cast("float64"), /precision loss/);
  const negative = Frame.fromArrow(new Table({ i: vectorFromArray([-1], new Int32()) })).getSeries("i");
  assert.throws(() => negative.cast("uint64"), /does not fit in uint64/);
  assert.throws(() => sample().getSeries("d").cast("int32"), /unsupported cast/);
});

test("toTensor(): uint64 becomes u64, date32 and timestamp_ns are refused", async () => {
  const frame = Frame.fromArrow(
    new Table({ u: vectorFromArray([MAX_U64, 1n], new Uint64()), d: dateVector([1, 2]), ns: timestampVector([1n, 2n], new TimestampNanosecond(null)) }),
  );
  const tensor = (await frame.getSeries("u").toTensor()) as { dtype: string; data: BigUint64Array };
  assert.equal(tensor.dtype, "u64");
  assert.deepEqual([...tensor.data], [MAX_U64, 1n]);
  await assert.rejects(() => frame.getSeries("d").toTensor(), /cannot represent/);
  await assert.rejects(() => frame.getSeries("ns").toTensor(), /cannot represent/);
});

test("toCSV(): ISO dates, nine fractional digits, decimal integers", () => {
  assert.equal(
    sample().toCSV(),
    "d,ns,u\n" +
      "2024-03-01,2023-11-14T22:13:20.123456789Z,18446744073709551615\n" +
      ",,\n" +
      "1969-12-31,1969-12-31T23:59:59.999999999Z,0\n" +
      "1970-01-01,1970-01-01T00:00:00.000000000Z,9223372036854775808\n",
  );
});

test("toCSV(): the calendar agrees with Date over its whole range and still works beyond it", () => {
  const days: number[] = [-100_000_000, 100_000_000, -719_528, -719_529, 2_932_896, 2_932_897];
  for (let d = -800_000; d <= 3_000_000; d += 997) days.push(d);
  for (let d = 11_000; d <= 11_000 + 1461; d++) days.push(d); // every day of a leap cycle around 2000
  const lines = Frame.fromArrow(new Table({ d: dateVector(days) })).toCSV().trimEnd().split("\n").slice(1);
  assert.deepEqual(lines, days.map((d) => new Date(d * 86_400_000).toISOString().split("T")[0]));
  const far = Frame.fromArrow(new Table({ d: dateVector([-2147483648, 2147483647]) })).toCSV();
  assert.equal(far, "d\n-5877641-06-23\n+5881580-07-11\n");
});

// ---- pyarrow, both directions ---------------------------------------------------------------------------

test("pyarrow oracle: a pyarrow-written IPC file reads back as the stored values", oracle, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-174-"));
  try {
    const path = join(dir, "py.arrow");
    runPyarrowJson(
      `
import sys, datetime, json
import pyarrow as pa
t = pa.table({
  "d": pa.array([datetime.date(2024, 3, 1), None, datetime.date(1969, 12, 31), datetime.date(1970, 1, 1)], pa.date32()),
  "ns": pa.array([${NS}, None, -1, 0], pa.timestamp("ns", tz="UTC")),
  "u": pa.array([2**64 - 1, None, 0, 2**63], pa.uint64()),
  "dl": pa.array([[datetime.date(2024, 3, 1), None], None, [], [datetime.date(1969, 12, 31)]], pa.list_(pa.date32())),
  "s": pa.array([{"d": datetime.date(2024, 3, 1), "ns": ${NS}}, None, {"d": None, "ns": -1}, {"d": datetime.date(1970, 1, 2), "ns": None}],
                pa.struct([("d", pa.date32()), ("ns", pa.timestamp("ns"))])),
})
with pa.OSFile(sys.argv[1], "wb") as f, pa.ipc.new_file(f, t.schema) as w:
  w.write_table(t)
print(json.dumps(True))
`,
      path,
    );
    const frame = Frame.fromIPC(new Uint8Array(readFileSync(path)));
    assert.deepEqual(columnsOf(frame), {
      ...COLUMNS,
      dl: [[DAY, null], null, [], [-1]],
      s: [{ d: DAY, ns: NS }, null, { d: null, ns: -1n }, { d: 1, ns: null }],
    });
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test("pyarrow oracle: rebuilt columns written by toIPC() have the exact type and values", oracle, () => {
  const dir = mkdtempSync(join(tmpdir(), "frame-arrow-174-"));
  try {
    const path = join(dir, "js.arrow");
    const list = new Vector([
      makeData({
        type: new List(new Field("item", dateVector([0]).type, true)),
        length: 4,
        nullCount: 0,
        valueOffsets: new Int32Array([0, 1, 2, 2, 3]),
        child: dateVector([DAY, null, -1]).data[0],
      } as never),
    ]);
    const table = sample().toArrow();
    const frame = Frame.fromArrow(
      new Table({ d: table.getChild("d"), ns: table.getChild("ns"), u: table.getChild("u"), dl: list } as never),
    ).filter(lit(true)); // filter() rebuilds every column
    writeFileSync(path, frame.toIPC());
    const got = runPyarrowJson(
      `
import sys, json
import pyarrow as pa
t = pa.ipc.open_file(sys.argv[1]).read_all() if open(sys.argv[1], "rb").read(6) == b"ARROW1" else pa.ipc.open_stream(sys.argv[1]).read_all()
t.validate(full=True)
print(json.dumps({
  "types": [str(f.type) for f in t.schema],
  "d": [None if v is None else v.isoformat() for v in t["d"].to_pylist()],
  "ns": [None if v is None else str(v) for v in t["ns"].cast(pa.int64()).to_pylist()],
  "u": [None if v is None else str(v) for v in t["u"].to_pylist()],
  "dl": [[None if v is None else v.isoformat() for v in row] for row in t["dl"].to_pylist()],
}))
`,
      path,
    );
    assert.deepEqual(got, {
      types: ["date32[day]", "timestamp[ns, tz=UTC]", "uint64", "list<item: date32[day]>"],
      d: ["2024-03-01", null, "1969-12-31", "1970-01-01"],
      ns: [String(NS), null, "-1", "0"],
      u: [String(MAX_U64), null, "0", String(2n ** 63n)],
      dl: [["2024-03-01"], [null], [], ["1969-12-31"]],
    });
  } finally {
    rmSync(dir, { recursive: true });
  }
});
