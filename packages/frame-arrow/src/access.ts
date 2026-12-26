/**
 * Null-safe, precision-safe column access helpers.
 *
 * Every read in this module goes through `Vector.isValid()`/`Vector.get()`
 * (which consult the validity bitmap) — NEVER `Vector.toArray()`, whose null
 * slots hold garbage (docs/spikes/arrow-parity.md sharp edge #5).
 *
 * Timestamp columns get special handling (sharp edge #3): `Vector.get()`
 * returns a `number` of epoch-*milliseconds* for every unit, which silently
 * truncates microsecond precision. `timestampExactAt` instead reads the
 * underlying int64 buffer directly (chunk-transparent) to preserve exactness;
 * `timestampDateAt` is the explicit, documented-lossy `Date` convenience path.
 *
 * date32 follows the same rule: a cell is the stored value, the number of days
 * since 1970-01-01 (`number`, negative before it). `Vector.get()` would return
 * that day as epoch milliseconds instead, so `dateDaysAt` reads the int32
 * buffer. The rule also holds for a date32 or timestamp inside a list or a
 * struct. A decimal128 cell is its exact decimal text (see decimal.ts), where
 * `Vector.get()` would return the four 32-bit words it is stored in.
 *
 * Text that starts with a byte order mark needs text-marks.ts, because `Vector.get()` drops the mark. The functions for
 * one cell take `marks`: whether the column has such text. A caller that reads a whole column asks once.
 */
import { DataType, type Decimal, Vector } from "apache-arrow";
import { hasMarks, isTextType, textAt } from "./text-marks.ts";
import { DecimalValue, unscaledAt } from "./decimal.ts";
import { setKey } from "./keys.ts";
import { type DType, isNestedType, isTimestampDType } from "./dtype.ts";

const MS_PER_DAY = 86_400_000;

/**
 * Read the raw int64 buffer value backing a timestamp (or int64) Vector at
 * `index`, without going through `Vector.get()`'s float-ms coercion.
 * Chunk-transparent: walks `vector.data` (one entry per Arrow record batch)
 * and reads straight from each chunk's already offset-adjusted `.values`
 * BigInt64Array — verified empirically (chunk-probe in package history) that
 * `Data.values` is pre-sliced to `[0, chunk.length)`, so no additional
 * `chunk.offset` arithmetic is needed once you've found the right chunk.
 */
export function rawInt64At(vector: Vector, index: number): bigint | null {
  return rawValueAt(vector, index) as bigint | null;
}

/** The same direct buffer read for any fixed-width column (int32-backed date32, int64-backed timestamps, and a
 * decimal128's unscaled integer). */
function rawValueAt(vector: Vector, index: number): number | bigint | null {
  if (index < 0 || index >= vector.length) {
    throw new RangeError(`index ${index} out of bounds for vector of length ${vector.length}`);
  }
  if (!vector.isValid(index)) return null;
  let acc = 0;
  for (const chunk of vector.data) {
    if (index < acc + chunk.length) {
      if (DataType.isDecimal(vector.type)) return unscaledAt(chunk.values as Uint32Array, index - acc);
      const values = chunk.values as unknown as BigInt64Array | Int32Array;
      return values[index - acc] as number | bigint;
    }
    acc += chunk.length;
  }
  throw new RangeError(`index ${index} out of bounds`);
}

/** Exact epoch value (in the column's own unit — ms, us or ns) as a bigint, or null. */
export function timestampExactAt(vector: Vector, index: number): bigint | null {
  return rawInt64At(vector, index);
}

/** Convenience, ms-truncated: reads via Vector.get(), which apache-arrow always
 * returns as epoch-milliseconds (a `number`) for every timestamp unit. */
export function timestampDateAt(vector: Vector, index: number): Date | null {
  const ms = vector.get(index) as number | null;
  return ms === null ? null : new Date(ms);
}

/** The stored day count of a date32 column (days since 1970-01-01), or null. */
export function dateDaysAt(vector: Vector, index: number): number | null {
  return rawValueAt(vector, index) as number | null;
}

/** Convenience: the UTC midnight that starts a date32 cell's day, as a `Date`. */
export function dateDateAt(vector: Vector, index: number): Date | null {
  const days = dateDaysAt(vector, index);
  return days === null ? null : new Date(days * MS_PER_DAY);
}

/** True for the types whose cells are read from the stored buffer, not Arrow's converting `get()`, at every nesting
 * level, and which vector-build.ts builds from their buffer, never with Arrow's converting builder. */
export function isStoredType(type: DataType): boolean {
  return DataType.isDate(type) || DataType.isTimestamp(type) || DataType.isDecimal(type);
}

function decimalAt(vector: Vector, index: number): DecimalValue | null {
  const unscaled = rawValueAt(vector, index) as bigint | null;
  return unscaled === null ? null : new DecimalValue(unscaled, (vector.type as Decimal).scale);
}

/** Cell of a column whose type satisfies {@link isStoredType}. */
function storedValueAt(vector: Vector, index: number): unknown {
  return DataType.isDecimal(vector.type) ? (decimalAt(vector, index)?.toString() ?? null) : rawValueAt(vector, index);
}

/**
 * A cell as expression evaluation sees it: `Vector.get()` (so timestamps are epoch milliseconds, see eval-expr.ts),
 * except that date32 is its stored day count, the same number `toRows()` and `Series.toArray()` return, and decimal128
 * a {@link DecimalValue}, which compares by value.
 */
export function exprValueAt(vector: Vector, index: number, marks: boolean): unknown {
  if (marks) return innerValueAt(vector, index, true); // text, or something that holds text
  if (DataType.isDecimal(vector.type)) return decimalAt(vector, index);
  return DataType.isDate(vector.type) ? dateDaysAt(vector, index) : (vector.get(index) as unknown);
}

/** A cell as used for ordering: like {@link exprValueAt}, but a timestamp is its exact
 * bigint, because distinct values can round to the same epoch-millisecond float, and a decimal128 its unscaled integer. */
export function keyValueAt(vector: Vector, index: number, marks: boolean): unknown {
  if (marks && isTextType(vector.type)) return textAt(vector, index);
  return isStoredType(vector.type) ? rawValueAt(vector, index) : (vector.get(index) as unknown);
}

/** Plain-JS value of the item or field value at `index`: the stored value of a date or timestamp, a plain array or
 * object for a list or struct inside a list or struct. */
function innerValueAt(vector: Vector, index: number, marks: boolean): unknown {
  if (marks && isTextType(vector.type)) return textAt(vector, index);
  if (isStoredType(vector.type)) return storedValueAt(vector, index);
  const raw = vector.get(index) as unknown;
  if (raw === null || raw === undefined) return null;
  return isNestedType(vector.type) ? nestedCellAt(vector, index, raw, marks) : raw;
}

/** The `[key, value]` pairs of a map cell, in stored order. Arrow's own `MapRow` turns every key into a string property,
 * which loses the key's type and order and all but the last of repeated keys. */
function mapPairsAt(vector: Vector, index: number, marks: boolean): [unknown, unknown][] {
  let i = index;
  const chunk = vector.data.find((d) => i < d.length || ((i -= d.length), false)) as (typeof vector.data)[number];
  const [start, end] = [chunk.valueOffsets[i] as number, chunk.valueOffsets[i + 1] as number];
  const entries = new Vector([chunk.children[0] as never]) as Vector;
  const [keys, values] = [entries.getChildAt(0) as Vector, entries.getChildAt(1) as Vector];
  return Array.from({ length: end - start }, (_, k) => [innerValueAt(keys, start + k, marks), innerValueAt(values, start + k, marks)]);
}

/** Plain-JS value of a list, struct or map cell; dates and timestamps in it are the stored value. */
function nestedCellAt(vector: Vector, index: number, raw: unknown, marks: boolean): unknown {
  if (DataType.isMap(vector.type)) return mapPairsAt(vector, index, marks);
  const isOwn = (type: DataType) => isStoredType(type) || isNestedType(type) || (marks && isTextType(type));
  const children = vector.type.children;
  if (DataType.isList(vector.type)) {
    const items = raw as Vector;
    return isOwn(children[0].type)
      ? Array.from({ length: items.length }, (_, i) => innerValueAt(items, i, marks))
      : (items.toJSON() as unknown);
  }
  const out: Record<string, unknown> = {}; // Arrow's own toJSON() loses a field called __proto__
  let k = 0;
  for (const [name, value] of raw as Iterable<[string, unknown]>) {
    const { type } = children[k];
    setKey(out, name, isOwn(type) ? innerValueAt(vector.getChildAt(k) as Vector, index, marks) : value);
    k++;
  }
  return out;
}

/** A single materialized cell value, dtype-aware. List/struct/map cells are
 * flattened to plain arrays/objects/pairs (never Arrow's Vector/StructRow proxies). */
export function cellAt(vector: Vector, index: number, dtype: DType, marks: boolean): unknown {
  if (isTimestampDType(dtype)) return timestampExactAt(vector, index);
  if (dtype === "date32" || dtype === "decimal128") return storedValueAt(vector, index);
  if (marks && isTextType(vector.type)) return textAt(vector, index);
  const raw = vector.get(index) as unknown;
  if (raw === null || raw === undefined) return null;
  if (dtype === "list" || dtype === "struct" || dtype === "map") {
    return nestedCellAt(vector, index, raw, marks);
  }
  return raw;
}

/** Materialize an entire column to a plain JS array (dtype-aware, null-safe). */
export function columnToArray(vector: Vector, dtype: DType): unknown[] {
  const out: unknown[] = new Array(vector.length);
  const marks = hasMarks(vector);
  for (let i = 0; i < vector.length; i++) out[i] = cellAt(vector, i, dtype, marks);
  return out;
}
