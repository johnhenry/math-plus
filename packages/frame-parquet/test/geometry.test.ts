/** GeoParquet files: reading a geometry column is refused, and the other columns can be read whatever the "geo" metadata says. */
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { parquetWriteBuffer } from "hyparquet-writer";
import { lazyParquetFrame, readParquet, readParquetFile, scanParquet, scanParquetLazy } from "../src/index.ts";
import { FIXTURES_DIR } from "./helpers.ts";

const fixture = (name: string) => fileURLToPath(new URL(name, FIXTURES_DIR));
const refusal = (column: string, detail: RegExp) => (e: Error) =>
  e.name === "UnsupportedParquetTypeError" && e.message.startsWith(`column "${column}" has a Parquet type`) && detail.test(e.message);

test("files of geopandas: the geometry column is refused, the others are read", async () => {
  for (const [name, type] of [["geo_wkb.parquet", /logical_type=GEOMETRY/], ["geo_spherical.parquet", /logical_type=GEOGRAPHY/]] as const) {
    const path = fixture(name);
    for (const read of [readParquet, scanParquet, scanParquetLazy]) {
      await assert.rejects(read(path), refusal("geometry", type), name);
      await assert.rejects(read(path, { columns: ["id", "geometry"] }), refusal("geometry", type), name);
      const frame = await (await read(path, { columns: ["id", "name"] })).collectAsync();
      assert.deepEqual(frame.toRows(), [{ id: 1n, name: "New York" }, { id: 2n, name: "Paris" }, { id: 3n, name: null }]);
    }
    await assert.rejects(readParquet(path, { columns: ["id"], filter: { geometry: { $eq: "x" } } }), /GEO(METRY|GRAPHY) columns are not supported/);
  }
  const points = await readParquet(fixture("geo_arrow.parquet"));
  assert.deepEqual(points.toRows().map((row) => row.geometry), [{ x: -73.98, y: 40.75 }, { x: 2.35, y: 48.86 }]);
});

const bytes = (text: string) => new TextEncoder().encode(text);
/** `id`, `geom` (binary without a type) and `text`, with `geo` as the value of the "geo" key. */
function fileWith(geo: string | undefined): ArrayBuffer {
  return parquetWriteBuffer({
    columnData: [
      { name: "id", data: [1, 2], type: "INT32" },
      { name: "geom", data: [bytes("one"), bytes("two")], type: "BYTE_ARRAY" },
      { name: "text", data: ["a", "b"], type: "STRING" },
    ],
    kvMetadata: [{ key: "other", value: "{" }, ...(geo === undefined ? [] : [{ key: "geo", value: geo }])],
  });
}
const all = [{ id: 1, geom: "one", text: "a" }, { id: 2, geom: "two", text: "b" }];
const others = all.map(({ id, text }) => ({ id, text }));

test("any \"geo\" metadata leaves the other columns readable, and never gives a geometry as text", async () => {
  const wkb = { encoding: "WKB" };
  const deep = (n: number) => "[".repeat(n) + "]".repeat(n);
  const many = Object.fromEntries(Array.from({ length: 50_000 }, (_, i) => [`c${i}`, wkb]));
  const damaged = /may be a geometry: the "geo" metadata of the file is not valid JSON/;
  const geometry = /logical_type=GEOMETRY/;
  const cases: [string, string | undefined, RegExp | null][] = [
    ["none", undefined, null],
    ["empty", "", null],
    ["not JSON", "{", damaged],
    ["cut off", JSON.stringify({ columns: { geom: wkb } }).slice(0, -3), damaged],
    ["long and not JSON", "[".repeat(1_000_000), damaged],
    ["geometry", JSON.stringify({ columns: { geom: wkb } }), geometry],
    ["geography", JSON.stringify({ columns: { geom: { ...wkb, edges: "spherical" } } }), /logical_type=GEOGRAPHY/],
    ["a wrong crs", JSON.stringify({ columns: { geom: { ...wkb, crs: { id: {} } } } }), geometry],
    ["the crs is a text", JSON.stringify({ columns: { geom: { ...wkb, crs: "EPSG:4326" } } }), geometry],
    ["the entry is null", JSON.stringify({ columns: { geom: null } }), geometry],
    ["the entry is a text", JSON.stringify({ columns: { geom: "WKB" } }), geometry],
    ["another entry is null", JSON.stringify({ columns: { id: null, x: null } }), null],
    ["another encoding", JSON.stringify({ columns: { geom: { encoding: "WKT" } } }), null],
    ["other binary columns", JSON.stringify({ columns: { id: wkb, text: wkb } }), null],
    ["names of Object.prototype", '{"columns":{"__proto__":{"geom":{"encoding":"WKB"}},"constructor":null}}', null],
    ["50,000 columns", JSON.stringify({ columns: { ...many, geom: wkb } }), geometry],
    ["deep", `{"columns":{"geom":{"encoding":"WKB","crs":${deep(1000)}}}}`, geometry],
    ...["null", "5", '"geo"', "[]", "{}", '{"columns":null}', '{"columns":[]}', '{"columns":"geom"}', '{"columns":[null]}'].map(
      (geo) => [geo, geo, null] as [string, string, null],
    ),
  ];
  for (const [name, geo, refused] of cases) {
    const file = fileWith(geo);
    assert.deepEqual((await readParquetFile(file, { columns: ["id", "text"] })).toRows(), others, name);
    assert.deepEqual((await (await lazyParquetFrame(file, { columns: ["id", "text"] })).collectAsync()).toRows(), others, name);
    if (refused) {
      await assert.rejects(readParquetFile(file), refusal("geom", refused), name);
      await assert.rejects(lazyParquetFrame(file), refusal("geom", refused), name);
    } else {
      assert.deepEqual((await readParquetFile(file)).toRows(), all, name);
      assert.deepEqual((await (await lazyParquetFrame(file)).collectAsync()).toRows(), all, name);
    }
  }
});
