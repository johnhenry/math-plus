import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import {
  type DataType,
  Field,
  Float64,
  Int32,
  Int64,
  List,
  Struct,
  Table,
  TimestampMicrosecond,
  TimestampMillisecond,
  TimestampNanosecond,
  Utf8,
  vectorFromArray,
} from "apache-arrow";
import { col, fn, Frame } from "../src/index.ts";
import { buildVector } from "../src/vector-build.ts";
import { PYARROW_SKIP_REASON, PYTHON, runPyarrowJson, timestampVector } from "./helpers.ts";

function salesTable(): Table {
  return new Table({
    region: vectorFromArray(["west", "east", "west", "east", "west"], new Utf8()),
    amount: vectorFromArray([10, 20, 30, null, 50], new Float64()),
  });
}

test("groupBy(...).aggregate({...}) computes count/sum/mean/stddev per group", () => {
  const frame = Frame.fromArrow(salesTable());
  const grouped = frame
    .groupBy("region")
    .aggregate({
      n: fn.count(),
      total: fn.sum(col("amount")),
      avg: fn.mean(col("amount")),
    })
    .sortBy("region");

  const rows = grouped.toRows();
  assert.deepEqual(rows, [
    { region: "east", n: 2n, total: 20, avg: 20 },
    { region: "west", n: 3n, total: 90, avg: 30 },
  ]);
});

test("fn.count() with no argument counts rows including nulls; fn.sum/mean skip nulls", () => {
  const frame = Frame.fromArrow(salesTable());
  const grouped = frame.groupBy("region").aggregate({ n: fn.count() }).sortBy("region");
  assert.deepEqual(
    grouped.toRows().map((r) => r.n),
    [2n, 3n],
  );
});

test("fn.stddev() is sample stddev (ddof=1), 0 for single-element groups", () => {
  const frame = Frame.fromArrow(
    new Table({
      g: vectorFromArray(["a", "a", "a", "b"], new Utf8()),
      v: vectorFromArray([2, 4, 4, 100], new Float64()),
    }),
  );
  const grouped = frame.groupBy("g").aggregate({ sd: fn.stddev(col("v")) }).sortBy("g");
  const rows = grouped.toRows();
  // group a: values [2,4,4], mean=10/3, sample variance = ((2-10/3)^2+(4-10/3)^2+(4-10/3)^2)/2
  const mean = 10 / 3;
  const variance = ((2 - mean) ** 2 + (4 - mean) ** 2 + (4 - mean) ** 2) / 2;
  assert.ok(Math.abs((rows[0]?.sd as number) - Math.sqrt(variance)) < 1e-9);
  assert.equal(rows[1]?.sd, 0); // single-element group "b"
});

test("groupBy().aggregate() schema is computable WITHOUT collecting (keys + agg output types, no data touch)", () => {
  const frame = Frame.fromArrow(salesTable());
  const grouped = frame.groupBy("region").aggregate({ total: fn.sum(col("amount")) });
  const schema = grouped.schema; // must not throw / must not require .collect()
  assert.deepEqual(
    schema.map((f) => f.name),
    ["region", "total"],
  );
  assert.equal(schema[1]?.dtype, "float64");
});

test("selecting only the group key after aggregate() prunes away the never-materialized agg columns", () => {
  const frame = Frame.fromArrow(salesTable());
  const grouped = frame
    .groupBy("region")
    .aggregate({ total: fn.sum(col("amount")), avg: fn.mean(col("amount")) })
    .select("region")
    .sortBy("region");
  assert.deepEqual(grouped.toRows(), [{ region: "east" }, { region: "west" }]);
});

// ---- group keys of every type (issue #205) ----------------------------------------------------------

function groups(values: readonly unknown[], type: DataType): unknown[] {
  return Frame.fromArrow(new Table({ k: buildVector(values, type) } as never))
    .groupBy("k")
    .aggregate({ n: fn.count() })
    .toRows()
    .map((r) => [r.k, Number(r.n)]);
}

test("groupBy on a timestamp column of any unit returns the stored bigint keys", () => {
  const t = 1737000000000001n;
  for (const type of [new TimestampMillisecond(null), new TimestampMicrosecond(null), new TimestampNanosecond("UTC")]) {
    assert.deepEqual(groups([t, t + 1n, null, t, null], type), [
      [t, 2],
      [t + 1n, 1],
      [null, 2],
    ]);
  }
});

test("timestamp groups match pyarrow", { skip: PYTHON ? false : PYARROW_SKIP_REASON }, () => {
  const values = [5n, -5n, 1737000000000001n, 5n, 1737000000000002n, 1737000000000001n, 2n ** 62n, 2n ** 62n + 1n];
  for (const [unit, type] of [["ms", new TimestampMillisecond(null)], ["us", new TimestampMicrosecond(null)]] as const) {
    const want = runPyarrowJson(
      `
import json, sys, pyarrow as pa
k = pa.array([int(v) for v in sys.argv[1].split(",")], pa.int64()).cast(pa.timestamp(sys.argv[2]))
g = pa.table({"k": k}).group_by("k").aggregate([("k", "count")])
print(json.dumps(sorted([str(a), n] for a, n in zip(g["k"].cast(pa.int64()).to_pylist(), g["k_count"].to_pylist()))))
`,
      values.join(","),
      unit,
    );
    const frame = Frame.fromArrow(new Table({ k: timestampVector(values, type) } as never));
    const rows = frame.groupBy("k").aggregate({ n: fn.count() }).toRows();
    assert.deepEqual(rows.map((r) => [String(r.k), Number(r.n)]).sort((a, b) => ((a[0] as string) < (b[0] as string) ? -1 : 1)), want);
  }
});

test("groupBy on a list or struct column returns the keys themselves", () => {
  const list = (item: DataType) => new List(new Field("item", item, true));
  assert.deepEqual(groups([[1, 2], [3], [1, 2], [], null], list(new Int32())), [
    [[1, 2], 2],
    [[3], 1],
    [[], 1],
    [null, 1],
  ]);
  const big = 2n ** 60n;
  assert.deepEqual(groups([[big], [big + 1n], [big]], list(new Int64())), [
    [[big], 2],
    [[big + 1n], 1],
  ]);
  const struct = new Struct([new Field("id", new Int64(), true), new Field("at", new TimestampNanosecond(null), true)]);
  assert.deepEqual(groups([{ id: 1n, at: 7n }, { id: 1n, at: 8n }, { id: 1n, at: 7n }], struct), [
    [{ id: 1n, at: 7n }, 2],
    [{ id: 1n, at: 8n }, 1],
  ]);
});

test("NaN and null are separate groups", () => {
  assert.deepEqual(groups([NaN, null, NaN, 0, -0], new Float64()), [
    [NaN, 2],
    [null, 1],
    [0, 2],
  ]);
});
