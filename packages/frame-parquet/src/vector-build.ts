/**
 * Plain-JS-array -> Arrow Vector construction for the read path.
 *
 * Same two rules as frame-arrow's own src/vector-build.ts (not reusable
 * directly — it isn't exported from @johnhenry/math-plus-frame-arrow's public surface,
 * see schema.ts's doc comment), ported here because they apply equally to
 * data hyparquet hands back:
 * - Always pass an EXPLICIT Arrow type — never `vectorFromArray(values)`
 *   type inference, which would silently dictionary-encode plain string
 *   arrays (docs/spikes/arrow-parity.md sharp edge #4).
 * - Timestamp columns never go through `vectorFromArray`/a Builder (sharp
 *   edge #2); built via `makeData` + `BigInt64Array` directly. hyparquet
 *   already hands back exact BigInt epoch values for timestamp columns (see
 *   read.ts), so no precision is lost feeding them straight into this path.
 * - DATE columns arrive as day counts and are built from an `Int32Array`,
 *   because Arrow's date builder expects milliseconds. A list or struct that
 *   holds a DATE, a timestamp or another list or struct is assembled from
 *   children built the same way, and so is every map.
 */
import { DataType, type Field, makeData, type Timestamp, Vector, vectorFromArray } from "apache-arrow";

/** Item and field types that Arrow's own list and struct builders must not be given. */
const needsOwnBuild = (type: DataType): boolean =>
  DataType.isDate(type) || DataType.isDecimal(type) || DataType.isTimestamp(type) || DataType.isList(type) || DataType.isStruct(type) || DataType.isMap(type);

export function buildVector(values: readonly unknown[], type: DataType): Vector {
  if (DataType.isTimestamp(type)) {
    return buildTimestampVector(values as readonly (bigint | null | undefined)[], type);
  }
  if (DataType.isDate(type)) {
    const data = Int32Array.from(values as readonly (number | null | undefined)[], (v) => v ?? 0);
    return new Vector([makeData({ type, length: values.length, ...validity(values), data } as never)]);
  }
  if (DataType.isDecimal(type)) {
    // unscaled integers (see read.ts), as Arrow stores them: 128 bits, low word first
    const data = new BigUint64Array(values.length * 2);
    values.forEach((v, i) => {
      const unscaled = (v ?? 0n) as bigint;
      data[2 * i] = BigInt.asUintN(64, unscaled);
      data[2 * i + 1] = BigInt.asUintN(64, unscaled >> 64n);
    });
    return new Vector([makeData({ type, length: values.length, ...validity(values), data: new Uint32Array(data.buffer) } as never)]);
  }
  if (DataType.isList(type) && needsOwnBuild((type.children[0] as Field).type)) return buildListVector(values, type);
  if (DataType.isStruct(type) && type.children.some((f: Field) => needsOwnBuild(f.type))) return buildStructVector(values, type);
  if (DataType.isMap(type)) return buildMapVector(values as readonly ([unknown, unknown][] | null)[], type);
  return vectorFromArray(values as never[], type as never);
}

function buildTimestampVector(values: readonly (bigint | null | undefined)[], type: Timestamp): Vector {
  const n = values.length;
  const data = new BigInt64Array(n);
  const nullBitmap = new Uint8Array(Math.max(1, Math.ceil(n / 8)));
  let nullCount = 0;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v === null || v === undefined) {
      nullCount++;
    } else {
      data[i] = v;
      nullBitmap[i >> 3] |= 1 << (i & 7); // bit=1 means valid, per Arrow validity-bitmap convention
    }
  }
  return new Vector([makeData({ type, length: n, nullCount, nullBitmap, data })]);
}

/** Validity bitmap for `values`; a set bit means valid, per the Arrow convention. */
function validity(values: readonly unknown[]): { nullBitmap: Uint8Array; nullCount: number } {
  const nullBitmap = new Uint8Array(Math.max(1, Math.ceil(values.length / 8)));
  let nullCount = 0;
  for (let i = 0; i < values.length; i++) {
    if (values[i] === null || values[i] === undefined) nullCount++;
    else nullBitmap[i >> 3] = (nullBitmap[i >> 3] as number) | (1 << (i & 7));
  }
  return { nullBitmap, nullCount };
}

function buildListVector(values: readonly unknown[], type: DataType): Vector {
  const items: unknown[] = [];
  const valueOffsets = new Int32Array(values.length + 1);
  values.forEach((v, i) => {
    if (v !== null && v !== undefined) for (const item of v as Iterable<unknown>) items.push(item ?? null);
    valueOffsets[i + 1] = items.length;
  });
  const child = buildVector(items, (type.children[0] as Field).type).data[0];
  return new Vector([makeData({ type, length: values.length, ...validity(values), valueOffsets, child } as never)]);
}

function buildStructVector(values: readonly unknown[], type: DataType): Vector {
  const children = (type.children as Field[]).map(
    (f) =>
      buildVector(
        values.map((v) => (v as Record<string, unknown> | null | undefined)?.[f.name] ?? null),
        f.type,
      ).data[0],
  );
  return new Vector([makeData({ type, length: values.length, ...validity(values), children } as never)]);
}

function buildMapVector(values: readonly ([unknown, unknown][] | null | undefined)[], type: DataType): Vector {
  const pairs = values.flatMap((v) => v ?? []);
  const valueOffsets = new Int32Array(values.length + 1);
  values.forEach((v, i) => {
    valueOffsets[i + 1] = (valueOffsets[i] as number) + (v?.length ?? 0);
  });
  const entries = (type.children[0] as Field).type as DataType;
  const children = (entries.children as Field[]).map((f, k) => buildVector(pairs.map((pair) => pair[k] ?? null), f.type).data[0]);
  const child = makeData({ type: entries, length: pairs.length, nullCount: 0, children } as never);
  return new Vector([makeData({ type, length: values.length, ...validity(values), valueOffsets, child } as never)]);
}
