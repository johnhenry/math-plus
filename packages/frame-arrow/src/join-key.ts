/**
 * How `join` and `groupBy` compare keys, and the conversion of an unmatched right-hand join key into the left key
 * column's type. Both work on stored cells (`columnToArray`), where a timestamp is its bigint at every level.
 *
 * A right/outer join returns one key column, typed like the left frame's, so a key that only the right frame has must
 * be converted when the two types differ. The conversion is exact or it throws: the result always equals the original
 * key under the rules the join compares keys with (numbers by value, timestamps by instant).
 */
import { DataType, type Field } from "apache-arrow";
import { describeField, type DType, dtypeLabel, type FieldDescriptor, isNestedType, isNumericDType, mapEntryFields } from "./dtype.ts";
import { bigintSafeReplacer } from "./safe-json.ts";

const NANOS_PER_UNIT: Partial<Record<DType, bigint>> = { timestamp_ms: 1_000_000n, timestamp_us: 1_000n, timestamp_ns: 1n };

/**
 * Text that is the same for two keys exactly when they are equal: numbers by exact value whatever their type (int64 `1n`
 * is float64 `1.0`, but no key is rounded), two timestamps by instant, lists, structs and maps by their contents (maps by
 * their pairs in stored order).
 * `other` is the type of the column that the key is compared with.
 */
export function keyText(value: unknown, type: DataType, other: DataType = type): string {
  if (value === null || value === undefined) return "null";
  if (DataType.isList(type)) {
    const item = (type.children[0] as Field).type;
    const otherItem = DataType.isList(other) ? (other.children[0] as Field).type : item;
    return `[${(value as unknown[]).map((v) => keyText(v, item, otherItem)).join(",")}]`;
  }
  if (DataType.isStruct(type)) {
    const fields = (type.children as Field[]).map((f, k) => {
      const otherField = DataType.isStruct(other) ? (other.children[k] as Field | undefined) : undefined;
      return `${JSON.stringify(f.name)}:${keyText((value as Record<string, unknown>)[f.name], f.type, otherField?.type)}`;
    });
    return `{${fields.join(",")}}`;
  }
  if (DataType.isMap(type)) {
    const own = mapEntryFields(type);
    const others = DataType.isMap(other) ? mapEntryFields(other) : own;
    const pairs = (value as [unknown, unknown][]).map((pair) => pair.map((v, k) => keyText(v, (own[k] as Field).type, (others[k] as Field).type)));
    return `<${pairs.map(([k, v]) => `${k}=>${v}`).join(",")}>`;
  }
  let v = value;
  if (DataType.isTimestamp(type)) {
    const count = value as bigint;
    if (DataType.isTimestamp(other)) return `t:${count * nanosPerUnit(type.unit)}`;
    // Compared with a plain number, a timestamp_us counts as milliseconds, as in expressions.
    if (type.unit === 2 /* MICROSECOND */) v = Number(count / 1000n) + Number(count % 1000n) / 1000;
  }
  if (typeof v === "number" && Number.isInteger(v) && !Number.isSafeInteger(v)) v = BigInt(v); // all of its digits
  return typeof v === "bigint" || typeof v === "number" ? `n:${v}` : JSON.stringify(v);
}

const nanosPerUnit = (unit: number): bigint => (unit === 1 ? 1_000_000n : unit === 2 ? 1_000n : 1n);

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
function convertExact(value: unknown, fromField: FieldDescriptor, toField: FieldDescriptor): unknown {
  if (value === null || value === undefined) return null;
  const from = fromField.dtype;
  const to = toField.dtype;
  if (from !== to && [fromField, toField].some((f) => isNestedType(f.arrowType))) return undefined;
  if (from === "list") {
    const [a, b] = [fromField, toField].map((f) => describeField(f.arrowType.children[0] as Field)) as [FieldDescriptor, FieldDescriptor];
    const items = (value as unknown[]).map((v) => convertExact(v, a, b));
    return items.includes(undefined) ? undefined : items;
  }
  if (from === "struct") {
    const [a, b] = [fromField.structFields ?? [], toField.structFields ?? []];
    if (a.length !== b.length || a.some((f, k) => f.name !== b[k]?.name)) return undefined;
    const cells = a.map((f, k) => convertExact((value as Record<string, unknown>)[f.name], f, b[k] as FieldDescriptor));
    return cells.includes(undefined) ? undefined : Object.fromEntries(a.map((f, k) => [f.name, cells[k]]));
  }
  if (from === "map") {
    const [a, b] = [fromField, toField].map((f) => [f.mapKey, f.mapValue]) as [FieldDescriptor[], FieldDescriptor[]];
    const pairs = (value as unknown[][]).map((pair) => pair.map((v, k) => convertExact(v, a[k] as FieldDescriptor, b[k] as FieldDescriptor)));
    return pairs.some((pair) => pair.includes(undefined)) ? undefined : pairs;
  }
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
  const out = convertExact(value, right, left);
  if (out === undefined) {
    const text = typeof value === "object" ? JSON.stringify(value, bigintSafeReplacer) : String(value);
    throw new RangeError(
      `join: key column "${left.name}" is ${dtypeLabel(left)} on the left and ${dtypeLabel(right)} on the right, and the ` +
        `right-only key ${text} cannot be stored as ${dtypeLabel(left)}. Convert the key columns to one type that ` +
        `holds every key before a right or outer join.`,
    );
  }
  return out;
}
