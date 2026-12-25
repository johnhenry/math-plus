/**
 * Plain-JS-array -> Arrow Vector construction, used whenever execute.ts needs
 * to materialize a NEW or row-reordered column (filter/sortBy/join/groupBy/
 * withColumns/fillNull all funnel through here).
 *
 * Two rules enforced everywhere in this module, both straight from
 * docs/spikes/arrow-parity.md:
 * - Every call passes an EXPLICIT Arrow type (sharp edge #4) — never
 *   `vectorFromArray(values)` type inference, which would silently
 *   dictionary-encode plain string arrays.
 * - Timestamp columns NEVER go through `vectorFromArray`/a Builder (sharp
 *   edge #2 — the timestamp[us]/[ns] builder does `BigInt(value * 1000)`,
 *   which throws on realistic inputs). They're built via `makeData` +
 *   `BigInt64Array` directly instead.
 *
 * date32 and uint64 are also built from their buffers: Arrow's date builder
 * takes milliseconds or a `Date`, not the day count this package uses, and its
 * 64-bit builder silently wraps a value that does not fit. Both throw here
 * instead when a value is out of range. A list that holds a date32, a timestamp
 * or a list or struct is assembled from children built the same way, and so is
 * every map and struct: Arrow's struct builder reads a field such as
 * "constructor" from the prototype of a cell, and a missing number as 0.
 */
import { DataType, Field, makeData, Null, RecordBatch, Schema, Struct, Table, type Timestamp, Vector, vectorFromArray } from "apache-arrow";
import { columnToArray, isStoredType } from "./access.ts";
import { writeDecimal } from "./decimal.ts";
import { fieldOf } from "./keys.ts";
import { describeField, isNestedType, mapEntryFields } from "./dtype.ts";

/** Item and field types that Arrow's own list and struct builders must not be given. */
const needsOwnBuild = (type: DataType): boolean => isStoredType(type) || isNestedType(type);

/** Build a Vector of the given Arrow type from plain JS values (bigint for timestamps/int64, null for nulls). */
export function buildVector(values: readonly unknown[], type: DataType): Vector {
  if (DataType.isTimestamp(type)) {
    return buildTimestampVector(values as readonly (bigint | null | undefined)[], type);
  }
  if (DataType.isDate(type)) return buildFixedWidth(values, type, new Int32Array(values.length), toDayCount);
  if (DataType.isDecimal(type)) {
    const data = new Uint32Array(values.length * 4);
    values.forEach((v, i) => {
      if (v !== null && v !== undefined) writeDecimal(data, i, v, type);
    });
    return new Vector([makeData({ type, length: values.length, ...validity(values), data } as never)]);
  }
  if (DataType.isInt(type) && type.bitWidth === 64 && !type.isSigned) {
    return buildFixedWidth(values, type, new BigUint64Array(values.length), toUint64);
  }
  if (DataType.isList(type) && needsOwnBuild((type.children[0] as Field).type)) return buildListVector(values, type);
  if (DataType.isStruct(type)) return buildStructVector(values, type);
  if (DataType.isMap(type)) return buildMapVector(values, type);
  // Explicit type always passed — never inference. Safe for utf8 (stays Utf8,
  // not silently dictionary-encoded), int64 (plain Int64 builder handles
  // bigint arrays fine; only the timestamp builder is broken), dictionary,
  // list, struct, and all fixed-width numeric/bool types.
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

function toDayCount(v: unknown): number {
  if (typeof v !== "number" || !Number.isInteger(v) || v < -2147483648 || v > 2147483647) {
    throw new RangeError(
      `a date32 value must be a whole number of days since 1970-01-01, got ${v instanceof Date ? "a Date" : String(v)} ` +
        `(from a Date: Math.floor(date.getTime() / 86400000))`,
    );
  }
  return v;
}

function toUint64(v: unknown): bigint {
  const big = typeof v === "bigint" ? v : BigInt(v as number);
  if (big < 0n || big > 0xffff_ffff_ffff_ffffn) {
    throw new RangeError(`${big} does not fit in uint64 (0 to 18446744073709551615)`);
  }
  return big;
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

function buildFixedWidth<T extends number | bigint>(
  values: readonly unknown[],
  type: DataType,
  data: { [index: number]: T },
  convert: (v: unknown) => T,
): Vector {
  for (let i = 0; i < values.length; i++) {
    if (values[i] !== null && values[i] !== undefined) data[i] = convert(values[i]);
  }
  return new Vector([makeData({ type, length: values.length, ...validity(values), data } as never)]);
}

/** Child column of a list or struct. A nested timestamp_ms/us may arrive as epoch milliseconds (a `number`, with a
 * fraction for microseconds) instead of the stored bigint: Arrow's own rows give that, and cells did before issue #205. */
function buildChild(values: unknown[], type: DataType): unknown {
  let stored = values;
  if (DataType.isTimestamp(type) && type.unit !== 3 /* NANOSECOND */) {
    stored = values.map((v) => {
      if (v === null || v === undefined || typeof v === "bigint") return v;
      const ms = Number(v);
      if (type.unit === 1 /* MILLISECOND */) return BigInt(ms);
      const whole = Math.trunc(ms);
      return BigInt(whole) * 1000n + BigInt(Math.round((ms - whole) * 1000));
    });
  }
  return buildVector(stored, type).data[0];
}

function buildListVector(values: readonly unknown[], type: DataType): Vector {
  const items: unknown[] = [];
  const valueOffsets = new Int32Array(values.length + 1);
  values.forEach((v, i) => {
    if (v !== null && v !== undefined) for (const item of v as Iterable<unknown>) items.push(item);
    valueOffsets[i + 1] = items.length;
  });
  const child = buildChild(items, (type.children[0] as Field).type);
  return new Vector([makeData({ type, length: values.length, ...validity(values), valueOffsets, child } as never)]);
}

function buildStructVector(values: readonly unknown[], type: DataType): Vector {
  const children = (type.children as Field[]).map(
    (f) =>
      buildChild(
        values.map((v) => fieldOf(v, f.name)),
        f.type,
      ),
  );
  return new Vector([makeData({ type, length: values.length, ...validity(values), children } as never)]);
}

/** A map cell is any iterable of `[key, value]` pairs: an array of pairs or a `Map`. */
function buildMapVector(values: readonly unknown[], type: DataType): Vector {
  const keys: unknown[] = [];
  const items: unknown[] = [];
  const valueOffsets = new Int32Array(values.length + 1);
  values.forEach((v, i) => {
    if (v !== null && v !== undefined) {
      for (const [key, value] of v as Iterable<[unknown, unknown]>) {
        if (key === null || key === undefined) throw new TypeError("a map key cannot be null");
        keys.push(key);
        items.push(value ?? null);
      }
    }
    valueOffsets[i + 1] = keys.length;
  });
  const [keyField, valueField] = mapEntryFields(type);
  const children = [buildChild(keys, keyField.type), buildChild(items, valueField.type)];
  const child = makeData({ type: (type.children[0] as Field).type, length: keys.length, nullCount: 0, children } as never);
  return new Vector([makeData({ type, length: values.length, ...validity(values), valueOffsets, child } as never)]);
}

/** Build a new Table containing only the given row indices of `table`, in that order.
 * Used for filter (indices = rows where the predicate is true) and sortBy (indices =
 * the sorted permutation). Rebuilds every surviving column via `columnToArray` +
 * `buildVector`, which is why a column must be dtype-supported to survive this path —
 * exactly why pruning it away earlier (never routing it through gatherRows) matters. */
export function gatherRows(table: Table, indices: readonly number[]): Table {
  const cols = new Map<string, Vector>();
  for (const field of table.schema.fields as Field[]) {
    const vector = table.getChild(field.name) as Vector;
    const desc = describeField(field);
    const values = columnToArray(vector, desc.dtype);
    const gathered = indices.map((i) => values[i]);
    cols.set(field.name, buildVector(gathered, field.type));
  }
  return tableOf(cols, indices.length);
}

/** A table of `cols`, which all have `numRows` rows, in the order of the map. `new Table({ name: vector })` would lose a
 * column called `__proto__` and put names such as "1" first (issue #240). */
export function tableOf(cols: ReadonlyMap<string, Vector>, numRows: number): Table {
  // `new Table({})` has no rows, but a frame whose own columns are all unused still has its rows: a constant or a count
  // needs to know how many (issue #215).
  if (cols.size === 0) return new Table({ rows: new Vector([makeData({ type: new Null(), length: numRows })]) }).select([]);
  const schema = new Schema([...cols].map(([name, vector]) => new Field(name, vector.type, vector.nullable)));
  if (numRows > 0) return new Table(schema, Object.fromEntries([...cols.values()].map((vector, i) => [`column ${i}`, vector])) as never);
  const children = [...cols.values()].map((vector) => vector.data[0]);
  return new Table(schema, [new RecordBatch(schema, makeData({ type: new Struct(schema.fields), length: 0, nullCount: 0, children } as never) as never)]);
}
