import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import {
  Bool,
  type DataType,
  Float32,
  Field,
  Float64,
  Int32,
  Int64,
  Int8,
  List,
  Struct,
  Table,
  Timestamp,
  TimestampMicrosecond,
  TimestampMillisecond,
  TimestampNanosecond,
  Uint64,
  Utf8,
  vectorFromArray,
} from "apache-arrow";
import { Frame } from "../src/index.ts";
import { dateVector, PYARROW_SKIP_REASON, PYTHON, runPyarrowJson, timestampVector } from "./helpers.ts";
import { buildVector } from "../src/vector-build.ts";

function usersFrame(): Frame {
  return Frame.fromArrow(
    new Table({
      id: vectorFromArray([1, 2, 3], new Int32()),
      name: vectorFromArray(["alice", "bob", "carol"], new Utf8()),
    }),
  );
}

function ordersFrame(): Frame {
  return Frame.fromArrow(
    new Table({
      id: vectorFromArray([1, 1, 4], new Int32()),
      item: vectorFromArray(["widget", "gadget", "orphan"], new Utf8()),
    }),
  );
}

test("inner join keeps only matching keys, and duplicates left rows for multiple right matches", () => {
  const joined = usersFrame().join(ordersFrame(), { on: "id", how: "inner" }).sortBy("item");
  const rows = joined.toRows();
  assert.deepEqual(
    rows.map((r) => [r.id, r.name, r.item]),
    [
      [1, "alice", "gadget"],
      [1, "alice", "widget"],
    ],
  );
});

test("left join keeps every left row, nulling right-side columns when unmatched", () => {
  const joined = usersFrame().join(ordersFrame(), { on: "id", how: "left" }).sortBy("name", "item");
  const rows = joined.toRows();
  assert.deepEqual(
    rows.map((r) => [r.id, r.name, r.item]),
    [
      [1, "alice", "gadget"],
      [1, "alice", "widget"],
      [2, "bob", null],
      [3, "carol", null],
    ],
  );
});

test("right join keeps every right row, nulling left-side columns when unmatched", () => {
  const joined = usersFrame().join(ordersFrame(), { on: "id", how: "right" }).sortBy("item");
  const rows = joined.toRows();
  assert.deepEqual(
    rows.map((r) => [r.id, r.name, r.item]),
    [
      [1, "alice", "gadget"],
      [4, null, "orphan"],
      [1, "alice", "widget"],
    ],
  );
});

test("outer join keeps everything from both sides", () => {
  const joined = usersFrame().join(ordersFrame(), { on: "id", how: "outer" });
  assert.equal(joined.length, 5); // alice x2, bob, carol, orphan(id=4)
});

test("null join keys never match, including a null on both sides (issue #102)", () => {
  const left = Frame.fromArrow(
    new Table({
      id: vectorFromArray([1, null, 3], new Int32()),
      name: vectorFromArray(["alice", "nullguy", "carol"], new Utf8()),
    }),
  );
  const right = Frame.fromArrow(
    new Table({
      id: vectorFromArray([1, null, 4], new Int32()),
      item: vectorFromArray(["widget", "nullitem", "orphan"], new Utf8()),
    }),
  );
  const joined = left.join(right, { on: "id", how: "inner" });
  // Only id=1 matches. The two null-keyed rows (one per side) must NOT match
  // each other -- NULL never equals NULL in a join (standard SQL/Arrow semantics).
  assert.deepEqual(joined.toRows(), [{ id: 1, name: "alice", item: "widget" }]);
});

test("a null join key never matches another null even under outer join (both null rows stay unmatched)", () => {
  const left = Frame.fromArrow(
    new Table({ id: vectorFromArray([null], new Int32()), name: vectorFromArray(["left-null"], new Utf8()) }),
  );
  const right = Frame.fromArrow(
    new Table({ id: vectorFromArray([null], new Int32()), item: vectorFromArray(["right-null"], new Utf8()) }),
  );
  const joined = left.join(right, { on: "id", how: "outer" }).sortBy("name", "item");
  // If null==null spuriously matched, this would collapse to a single row
  // with both name and item populated. Each side's null row must instead
  // surface as its own unmatched row, with the other side's columns null.
  assert.deepEqual(joined.toRows(), [
    { id: null, name: "left-null", item: null },
    { id: null, name: null, item: "right-null" },
  ]);
});

test("int64 and float64 join keys holding the same logical value match (issue #102)", () => {
  const left = Frame.fromArrow(
    new Table({
      id: vectorFromArray([1n, 2n], new Int64()),
      name: vectorFromArray(["alice", "bob"], new Utf8()),
    }),
  );
  const right = Frame.fromArrow(
    new Table({
      id: vectorFromArray([1.0, 2.0], new Float64()),
      item: vectorFromArray(["widget", "gadget"], new Utf8()),
    }),
  );
  const joined = left.join(right, { on: "id", how: "inner" }).sortBy("name");
  const rows = joined.toRows();
  assert.deepEqual(
    rows.map((r) => [r.name, r.item]),
    [
      ["alice", "widget"],
      ["bob", "gadget"],
    ],
  );
});

test("overlapping non-key column names get the configured suffix", () => {
  const left = Frame.fromArrow(
    new Table({ id: vectorFromArray([1], new Int32()), label: vectorFromArray(["L"], new Utf8()) }),
  );
  const right = Frame.fromArrow(
    new Table({ id: vectorFromArray([1], new Int32()), label: vectorFromArray(["R"], new Utf8()) }),
  );
  const joined = left.join(right, { on: "id" });
  assert.deepEqual(joined.columns, ["id", "label", "label_right"]);
  assert.deepEqual(joined.toRows(), [{ id: 1, label: "L", label_right: "R" }]);
});

// ---- right-only keys whose type differs from the left key column ------------------------------------

const MS = new TimestampMillisecond(null);
const US = new TimestampMicrosecond(null);
const NS = new TimestampNanosecond(null);

function keyFrame(values: readonly unknown[], type: DataType | "date32"): Frame {
  const k =
    type === "date32"
      ? dateVector(values as number[])
      : type instanceof Timestamp
        ? timestampVector(values as bigint[], type)
        : vectorFromArray(values as never[], type as never);
  return Frame.fromArrow(new Table({ k } as never));
}

function joinedKeys(left: Frame, right: Frame, how: "right" | "outer"): unknown[] {
  return left.join(right, { on: "k", how }).getSeries("k").toArray();
}

test("right and outer joins convert a right-only timestamp key to the left column's unit", () => {
  const cases: Array<[bigint[], Timestamp, bigint[], Timestamp, bigint]> = [
    [[1000n], NS, [1n, 7n], US, 7000n],
    [[1000000n], NS, [1n, -7n], MS, -7000000n],
    [[1000n], US, [1n, 7n], MS, 7000n],
    [[1n], US, [1000n, 7000n], NS, 7n],
    [[1n], MS, [1000n, 7000n], US, 7n],
    [[1n], MS, [1000000n, -7000000n], NS, -7n],
  ];
  for (const how of ["right", "outer"] as const) {
    for (const [l, lt, r, rt, want] of cases) {
      assert.deepEqual(joinedKeys(keyFrame(l, lt), keyFrame(r, rt), how), [l[0], want], `${how} ${lt} <- ${rt}`);
    }
    assert.deepEqual(joinedKeys(keyFrame([1n], NS), keyFrame([null, 2n], US), how).filter((k) => k !== 1n), [null, 2000n]);
  }
});

test("right and outer joins convert a right-only number key when the left type holds it exactly", () => {
  for (const how of ["right", "outer"] as const) {
    assert.deepEqual(joinedKeys(keyFrame([1n], new Int64()), keyFrame([1n, 5n], new Uint64()), how), [1n, 5n]);
    assert.deepEqual(joinedKeys(keyFrame([1n], new Uint64()), keyFrame([1n, 2n ** 63n - 1n], new Int64()), how), [1n, 2n ** 63n - 1n]);
    assert.deepEqual(joinedKeys(keyFrame([1n], new Int64()), keyFrame([1, 5], new Float64()), how), [1n, 5n]);
    assert.deepEqual(joinedKeys(keyFrame([1], new Float64()), keyFrame([1n, 5n], new Int64()), how), [1, 5]);
    assert.deepEqual(joinedKeys(keyFrame([1], new Int8()), keyFrame([1n, -128n], new Int64()), how), [1, -128]);
    assert.deepEqual(joinedKeys(keyFrame([1], "date32"), keyFrame([1, 5], new Int32()), how), [1, 5]);
  }
});

test("a right-only key the left type cannot hold throws and names the column and both types", () => {
  const cases: Array<[unknown[], DataType | "date32", unknown[], DataType | "date32", string, string]> = [
    [[1n], new Int64(), [2n ** 64n - 1n], new Uint64(), "int64", "uint64"],
    [[1n], new Uint64(), [-5n], new Int64(), "uint64", "int64"],
    [[1], new Int8(), [300], new Int32(), "int8", "int32"],
    [[1], new Int32(), [2.5], new Float64(), "int32", "float64"],
    [[1], new Float32(), [0.1], new Float64(), "float32", "float64"],
    [[1], new Float64(), [2n ** 53n + 1n], new Int64(), "float64", "int64"],
    [[true], new Bool(), [5], new Int32(), "bool", "int32"],
    [["a"], new Utf8(), [5], new Int32(), "utf8", "int32"],
    [[1], "date32", [86400000n], MS, "date32", "timestamp[ms]"],
    [[1n], new Int64(), [86400000n], US, "int64", "timestamp[us]"],
    [[1n], MS, [1500n], US, "timestamp[ms]", "timestamp[us]"],
    [[1n], US, [1500n], NS, "timestamp[us]", "timestamp[ns]"],
    [[1n], NS, [2n ** 62n], US, "timestamp[ns]", "timestamp[us]"], // past the int64 range of nanoseconds
  ];
  for (const how of ["right", "outer"] as const) {
    for (const [l, lt, r, rt, left, right] of cases) {
      assert.throws(
        () => joinedKeys(keyFrame(l, lt), keyFrame(r, rt), how),
        (e: Error) => e instanceof RangeError && e.message.includes(`key column "k" is ${left} on the left and ${right} on the right`),
        `${how} ${left} <- ${right}`,
      );
    }
  }
  // inner and left joins return no right-only key, so nothing has to be converted
  const inner = keyFrame([1n], new Int64()).join(keyFrame([1n, 2n ** 64n - 1n], new Uint64()), { on: "k" });
  assert.deepEqual(inner.getSeries("k").toArray(), [1n]);
});

// ---- keys are compared exactly (issue #205) ---------------------------------------------------------

const big = 2n ** 60n;
const listOf = (item: DataType): DataType => new List(new Field("item", item, true));
const structOf = (fields: Record<string, DataType>): DataType =>
  new Struct(Object.entries(fields).map(([name, type]) => new Field(name, type, true)));
const nestedFrame = (values: readonly unknown[], type: DataType): Frame =>
  Frame.fromArrow(new Table({ k: buildVector(values, type) } as never));

test("int64 join keys that round to the same number do not match", () => {
  const left = keyFrame([big, 5n, -big], new Int64());
  assert.deepEqual(left.join(keyFrame([big + 1n, 5n, -big - 1n], new Int64()), { on: "k" }).toRows(), [{ k: 5n }]);
  assert.deepEqual(left.join(keyFrame([-big, big], new Int64()), { on: "k" }).toRows(), [{ k: big }, { k: -big }]);
});

test("an int64 key matches a float64 key only when the values are equal", () => {
  const left = keyFrame([big, big + 1n, 1n], new Int64());
  assert.deepEqual(left.join(keyFrame([2 ** 60, 1, 1.5, NaN], new Float64()), { on: "k" }).toRows(), [{ k: big }, { k: 1n }]);
});

test("timestamp_us keys further than 2^53 from the epoch are compared exactly", () => {
  assert.equal(keyFrame([big], US).join(keyFrame([big + 1n], US), { on: "k" }).length, 0);
  assert.equal(keyFrame([big], US).join(keyFrame([big], US), { on: "k" }).length, 1);
});

test("the int64 keys that match are those pyarrow matches", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, () => {
  const l = [big, big + 1n, big + 2n, -big, 1n, 0n];
  const r = [big + 1n, big + 3n, -big - 1n, 1n, big + 2n];
  const want = runPyarrowJson(
    `
import json, sys, pyarrow as pa
l, r = (pa.table({"k": pa.array([int(v) for v in a.split(",")], pa.int64())}) for a in sys.argv[1:3])
print(json.dumps([str(v) for v in sorted(l.join(r, "k", join_type="inner")["k"].to_pylist())]))
`,
    l.join(","),
    r.join(","),
  );
  const got = keyFrame(l, new Int64()).join(keyFrame(r, new Int64()), { on: "k" }).sortBy("k").getSeries("k").toArray();
  assert.deepEqual(got.map(String), want);
});

test("list and struct keys compare by value and convert right-only keys to the left column's inner types", () => {
  const cases: Array<[unknown[], DataType, unknown[], DataType, unknown[]]> = [
    [[[1, 2]], listOf(new Int32()), [[1n, 2n], [3n, null]], listOf(new Int64()), [[1, 2], [3, null]]],
    [[[big]], listOf(new Int64()), [[big], [big + 1n]], listOf(new Int64()), [[big], [big + 1n]]],
    [[["a"]], listOf(new Utf8()), [["a"], [], null], listOf(new Utf8()), [["a"], [], null]],
    [[[7000n]], listOf(NS), [[7n], [8n]], listOf(US), [[7000n], [8000n]]],
    [
      [{ id: 1, at: 1000n }],
      structOf({ id: new Int32(), at: NS }),
      [{ id: 1n, at: 1n }, { id: 2n, at: 9n }],
      structOf({ id: new Int64(), at: US }),
      [{ id: 1, at: 1000n }, { id: 2, at: 9000n }],
    ],
  ];
  for (const how of ["right", "outer"] as const) {
    for (const [l, lt, r, rt, want] of cases) {
      assert.deepEqual(joinedKeys(nestedFrame(l, lt), nestedFrame(r, rt), how), want, `${how} ${lt} <- ${rt}`);
    }
  }
});

test("a right-only list or struct key the left type cannot hold throws instead of being changed", () => {
  const cases: Array<[unknown[], DataType, unknown[], DataType, RegExp]> = [
    [[[1]], listOf(new Int32()), [[2.5]], listOf(new Float64()), /list<int32> on the left and list<float64>.*key \[2\.5\]/],
    [[[1n]], listOf(MS), [[1500n]], listOf(US), /list<timestamp_ms> on the left and list<timestamp_us>/],
    [[{ a: 1 }], structOf({ a: new Int32() }), [{ b: 1 }], structOf({ b: new Int32() }), /struct<a: int32> on the left and struct<b: int32>/],
    [[{ a: 1 }], structOf({ a: new Int32() }), [[1]], listOf(new Int32()), /struct<a: int32> on the left and list<int32>/],
  ];
  for (const [l, lt, r, rt, message] of cases) {
    assert.throws(() => joinedKeys(nestedFrame(l, lt), nestedFrame(r, rt), "outer"), { name: "RangeError", message });
  }
});
