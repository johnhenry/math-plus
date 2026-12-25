/** `unique()` and `valueCounts()` tell apart the numbers that JSON writes as null, at every level (issue #218). */
import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { type DataType, DateDay, Field, Float64, List, Struct, Table, TimestampMicrosecond, Utf8 } from "apache-arrow";
import { Frame } from "../src/index.ts";
import { arrowTypeFor } from "../src/dtype.ts";
import { buildVector } from "../src/vector-build.ts";

const series = (values: unknown[], type: DataType) => Frame.fromArrow(new Table({ s: buildVector(values, type) })).getSeries("s");
const field = (type: DataType) => new Field("x", type, true);
const NUMBERS = [NaN, Infinity, -Infinity, null, 0, 1.5];

test("NaN, the infinities and null inside a list or struct are different values", () => {
  for (const [type, wrap] of [
    [new Struct([field(new Float64())]), (x: unknown) => ({ x })],
    [new List(field(new Float64())), (x: unknown) => [x]],
    [new List(field(new Struct([field(new Float64())]))), (x: unknown) => [{ x }]],
  ] as [DataType, (x: unknown) => unknown][]) {
    const cells = NUMBERS.map(wrap);
    const s = series([...cells, null, ...cells], type);
    assert.deepEqual(s.unique().toArray(), [...cells, null]);
    const counts = s.valueCounts();
    assert.deepEqual(counts.getSeries("value").toArray(), [...cells, null]);
    assert.deepEqual(counts.getSeries("count").toArray(), [...cells.map(() => 2n), 1n]);
  }
});

test("equal values are still counted together", () => {
  const cases: [unknown[], DataType][] = [
    [NUMBERS, new Float64()],
    [["a", "", "null", null], new Utf8()],
    [[true, false, null], arrowTypeFor("bool")],
    [[0, -1, null], new DateDay()],
    [[1n, 1700000000000001n, null], new TimestampMicrosecond()],
    [[[1n], [null], [], null], new List(field(new TimestampMicrosecond()))],
    [[{ x: "a" }, { x: null }, null], new Struct([field(new Utf8())])],
  ];
  for (const [values, type] of cases) assert.deepEqual(series([...values, ...values], type).unique().toArray(), values, String(type));
});
