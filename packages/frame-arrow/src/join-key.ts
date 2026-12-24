/**
 * Conversion of an unmatched right-hand join key into the left key column's type.
 *
 * A right/outer join returns one key column, typed like the left frame's, so a key that only the right frame has must
 * be converted when the two types differ. The conversion is exact or it throws: the result always equals the original
 * key under the rules the join compares keys with (numbers by value, timestamps by instant).
 */
import { type DType, dtypeLabel, type FieldDescriptor, isNumericDType } from "./dtype.ts";

const NANOS_PER_UNIT: Partial<Record<DType, bigint>> = { timestamp_ms: 1_000_000n, timestamp_us: 1_000n, timestamp_ns: 1n };

const signed = (bits: bigint): [bigint, bigint] => [-(2n ** (bits - 1n)), 2n ** (bits - 1n) - 1n];
const unsigned = (bits: bigint): [bigint, bigint] => [0n, 2n ** bits - 1n];
/** Range of the integer each of these types stores. */
const INTEGER_RANGE: Partial<Record<DType, [bigint, bigint]>> = {
  int8: signed(8n),
  int16: signed(16n),
  int32: signed(32n),
  int64: signed(64n),
  uint8: unsigned(8n),
  uint16: unsigned(16n),
  uint32: unsigned(32n),
  uint64: unsigned(64n),
  date32: signed(32n),
  timestamp_ms: signed(64n),
  timestamp_us: signed(64n),
  timestamp_ns: signed(64n),
};
const isString = (d: DType): boolean => d === "utf8" || d === "dictionary";

/** `value` as a cell of type `to`, or undefined when `to` cannot hold it exactly. */
function convertExact(value: unknown, from: DType, to: DType): unknown {
  if (from === to || (isString(from) && isString(to))) return value;

  const fromNanos = NANOS_PER_UNIT[from];
  const toNanos = NANOS_PER_UNIT[to];
  let v = value as number | bigint;
  if (fromNanos !== undefined && toNanos !== undefined) {
    const nanos = (value as bigint) * fromNanos;
    if (nanos % toNanos !== 0n) return undefined;
    v = nanos / toNanos;
  } else {
    // A number has no unit, so it converts only to and from the timestamps a join compares by their stored count;
    // a timestamp_us is compared as milliseconds. A date and a timestamp never convert.
    const other = fromNanos !== undefined ? to : from;
    const timestamp = fromNanos !== undefined ? from : toNanos !== undefined ? to : null;
    if (timestamp === "timestamp_us" || (timestamp !== null && other === "date32")) return undefined;
    for (const d of [from, to]) if (!isNumericDType(d) && INTEGER_RANGE[d] === undefined) return undefined;
  }

  const range = INTEGER_RANGE[to];
  if (range) {
    if (typeof v === "number" && !Number.isInteger(v)) return undefined;
    const big = BigInt(v);
    if (big < range[0] || big > range[1]) return undefined;
    return to === "int64" || to === "uint64" || toNanos !== undefined ? big : Number(big);
  }
  const n = to === "float32" ? Math.fround(Number(v)) : Number(v);
  // `==` compares a bigint with a number by exact value.
  // eslint-disable-next-line eqeqeq
  return n == v || Number.isNaN(v) ? n : undefined;
}

/** Convert one right-only key; throws a RangeError naming the column and both types when the left type cannot hold it. */
export function rightKeyAsLeft(value: unknown, right: FieldDescriptor, left: FieldDescriptor): unknown {
  if (value === null || value === undefined) return null;
  const out = convertExact(value, right.dtype, left.dtype);
  if (out === undefined) {
    throw new RangeError(
      `join: key column "${left.name}" is ${dtypeLabel(left)} on the left and ${dtypeLabel(right)} on the right, and the ` +
        `right-only key ${String(value)} cannot be stored as ${dtypeLabel(left)}. Convert the key columns to one type that ` +
        `holds every key before a right or outer join.`,
    );
  }
  return out;
}
