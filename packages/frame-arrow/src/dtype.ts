/**
 * Frame's v1 dtype surface — a coarse, JS-facing tag set that intentionally
 * does NOT try to mirror Arrow's full type system (see docs/spikes/arrow-parity.md
 * "v1 type claims"). Anything not in {@link DType} throws {@link UnsupportedTypeError}
 * the moment it is actually inspected — never silently mishandled.
 *
 * The spike froze this list so that it is never expanded silently. `date32`,
 * `timestamp_ns` and `uint64` were added explicitly by owner decision (issue
 * #174, recorded in the spike), each with a pyarrow oracle test; so was one
 * more nesting level (a list or struct inside a list or struct), `map` and
 * `decimal128`. Still deferred, one decision each: date64, time32/64,
 * duration, decimal256, a third nesting level, delta dictionaries, large_utf8/large_list.
 */
import {
  Bool,
  DataType,
  DateDay,
  Decimal,
  Dictionary,
  Field,
  Float32,
  Float64,
  Int16,
  Int32,
  Int64,
  Int8,
  List,
  Schema,
  TimestampMicrosecond,
  TimestampMillisecond,
  TimestampNanosecond,
  Uint16,
  Uint32,
  Uint64,
  Uint8,
  Utf8,
  type Vector,
} from "apache-arrow";

export type DType =
  | "bool"
  | "int8"
  | "int16"
  | "int32"
  | "uint8"
  | "uint16"
  | "uint32"
  | "int64"
  | "uint64"
  | "float32"
  | "float64"
  | "utf8"
  | "dictionary"
  | "timestamp_ms"
  | "timestamp_us"
  | "timestamp_ns"
  | "date32"
  | "decimal128"
  | "list"
  | "struct"
  | "map";

/** Human-readable rendering used in error messages and Field.describe(). */
export interface FieldDescriptor {
  readonly name: string;
  readonly dtype: DType;
  readonly nullable: boolean;
  /** IANA timezone name, or null for naive; only set for timestamp_ms/timestamp_us/timestamp_ns. */
  readonly timezone?: string | null;
  /** Total digits and fraction digits; only set for dtype === "decimal128". */
  readonly precision?: number;
  readonly scale?: number;
  /** Element dtype; only set for dtype === "list". */
  readonly itemDType?: DType;
  /** Full description of the element, for a list whose items are lists or structs; only set for dtype === "list". */
  readonly item?: FieldDescriptor;
  /** Fields of the nested struct; only set for dtype === "struct". */
  readonly structFields?: readonly FieldDescriptor[];
  /** Key and value types; only set for dtype === "map". */
  readonly mapKey?: FieldDescriptor;
  readonly mapValue?: FieldDescriptor;
  /** apache-arrow's own DataType, for escape-hatch access. */
  readonly arrowType: DataType;
}

/** How many list/struct/map levels a column may have: `list<struct<...>>` is two. */
const MAX_NESTING = 2;

export class UnsupportedTypeError extends TypeError {
  constructor(columnName: string, arrowType: DataType) {
    super(
      `column "${columnName}" has Arrow type ${arrowType.toString()} which @johnhenry/math-plus-frame-arrow v1 does not support ` +
        `(deferred: date64, time32/64, duration, decimal256, more than ${MAX_NESTING} levels of nesting, ` +
        `delta dictionaries, large_utf8/large_list — see docs/spikes/arrow-parity.md). ` +
        `Cast or drop this column in Arrow/pyarrow before loading it into a Frame.`,
    );
    this.name = "UnsupportedTypeError";
  }
}

/** True for the types whose cells hold other cells. */
export function isNestedType(type: DataType): boolean {
  return DataType.isList(type) || DataType.isStruct(type) || DataType.isMap(type);
}

/** The key field and the value field of a map type. Their names vary between writers, so they are found by position. */
export function mapEntryFields(type: DataType): [Field, Field] {
  return ((type.children[0] as Field).type as DataType).children as [Field, Field];
}

/** Classify an Arrow DataType into Frame's v1 DType tag, or throw. */
export function describeField(field: Field): FieldDescriptor {
  return describe(field, field, 0);
}

/** `column` is the whole column's field, for the error when `field`, which is `depth` levels inside it, is too deep. */
function describe(field: Field, column: Field, depth: number): FieldDescriptor {
  const type = field.type;
  const base = { name: field.name, nullable: field.nullable, arrowType: type };

  if (DataType.isBool(type)) return { ...base, dtype: "bool" };
  if (DataType.isUtf8(type)) return { ...base, dtype: "utf8" };
  if (DataType.isDictionary(type)) {
    if (!DataType.isUtf8(type.dictionary)) {
      throw new UnsupportedTypeError(field.name, type);
    }
    return { ...base, dtype: "dictionary" };
  }
  if (DataType.isInt(type)) {
    switch (type.bitWidth) {
      case 8:
        return { ...base, dtype: type.isSigned ? "int8" : "uint8" };
      case 16:
        return { ...base, dtype: type.isSigned ? "int16" : "uint16" };
      case 32:
        return { ...base, dtype: type.isSigned ? "int32" : "uint32" };
      case 64:
        return { ...base, dtype: type.isSigned ? "int64" : "uint64" };
      default:
        throw new UnsupportedTypeError(field.name, type);
    }
  }
  if (DataType.isFloat(type)) {
    switch (type.precision) {
      case 0: // HALF
        throw new UnsupportedTypeError(field.name, type); // f16 deferred (tensor-core parity note applies to Tensor, not Frame; Frame v1 doesn't claim it)
      case 1: // SINGLE
        return { ...base, dtype: "float32" };
      case 2: // DOUBLE
        return { ...base, dtype: "float64" };
      default:
        throw new UnsupportedTypeError(field.name, type);
    }
  }
  if (DataType.isTimestamp(type)) {
    if (type.unit === 1 /* MILLISECOND */) {
      return { ...base, dtype: "timestamp_ms", timezone: type.timezone ?? null };
    }
    if (type.unit === 2 /* MICROSECOND */) {
      return { ...base, dtype: "timestamp_us", timezone: type.timezone ?? null };
    }
    if (type.unit === 3 /* NANOSECOND */) {
      return { ...base, dtype: "timestamp_ns", timezone: type.timezone ?? null };
    }
    throw new UnsupportedTypeError(field.name, type); // seconds deferred
  }
  if (DataType.isDate(type)) {
    if (type.unit === 0 /* DAY */) return { ...base, dtype: "date32" };
    throw new UnsupportedTypeError(field.name, type); // date64 (milliseconds) deferred
  }
  if (DataType.isDecimal(type)) {
    const { precision, scale } = type;
    if (type.bitWidth !== 128 || scale < 0 || scale > precision) throw new UnsupportedTypeError(field.name, type);
    return { ...base, dtype: "decimal128", precision, scale };
  }
  if (isNestedType(type)) {
    if (depth === MAX_NESTING) throw new UnsupportedTypeError(column.name, column.type);
    if (DataType.isList(type)) {
      const item = describe(type.children[0] as Field, column, depth + 1);
      return { ...base, dtype: "list", itemDType: item.dtype, item };
    }
    if (DataType.isMap(type)) {
      const [mapKey, mapValue] = mapEntryFields(type).map((f) => describe(f, column, depth + 1)) as [FieldDescriptor, FieldDescriptor];
      if (isNestedType(mapKey.arrowType)) throw new UnsupportedTypeError(column.name, column.type);
      return { ...base, dtype: "map", mapKey, mapValue };
    }
    const names = (type.children as Field[]).map((child) => child.name);
    const twice = names.find((name, i) => names.indexOf(name) !== i);
    if (twice !== undefined) {
      // A cell is an object, which would keep only the last of them (issue #239).
      throw new Error(
        `column "${column.name}" has a struct with more than one field called "${twice}" (fields: ${names.join(", ")}). ` +
          `Rename one of them in Arrow/pyarrow before loading the column into a Frame, or leave it out with drop() before filter, sortBy or join.`,
      );
    }
    const structFields = (type.children as Field[]).map((child) => describe(child, column, depth + 1));
    return { ...base, dtype: "struct", structFields };
  }
  throw new UnsupportedTypeError(field.name, type);
}

export function describeSchema(schema: Schema): FieldDescriptor[] {
  return schema.fields.map((f: Field) => describeField(f));
}

/** Build the Arrow type for a given DType tag, used when constructing new columns internally. */
export function arrowTypeFor(
  dtype: DType,
  opts: { timezone?: string | null; itemType?: DataType; precision?: number; scale?: number } = {},
): DataType {
  switch (dtype) {
    case "bool":
      return new Bool();
    case "int8":
      return new Int8();
    case "int16":
      return new Int16();
    case "int32":
      return new Int32();
    case "uint8":
      return new Uint8();
    case "uint16":
      return new Uint16();
    case "uint32":
      return new Uint32();
    case "int64":
      return new Int64();
    case "uint64":
      return new Uint64();
    case "float32":
      return new Float32();
    case "float64":
      return new Float64();
    case "utf8":
      return new Utf8();
    case "dictionary":
      return new Dictionary(new Utf8(), new Int32());
    case "timestamp_ms":
      return new TimestampMillisecond(opts.timezone ?? null);
    case "timestamp_us":
      return new TimestampMicrosecond(opts.timezone ?? null);
    case "timestamp_ns":
      return new TimestampNanosecond(opts.timezone ?? null);
    case "date32":
      return new DateDay();
    case "decimal128":
      return new Decimal(opts.scale ?? 0, opts.precision ?? 38, 128);
    case "list":
      return new List(new Field("item", opts.itemType ?? new Float64(), true));
    case "struct":
    case "map":
      throw new Error(`arrowTypeFor(${dtype}) requires explicit field construction; not supported generically`);
    default: {
      const exhaustive: never = dtype;
      throw new Error(`unknown dtype "${exhaustive as string}"`);
    }
  }
}

export function isBigIntDType(dtype: DType): boolean {
  return dtype === "int64" || dtype === "uint64";
}

export function isTimestampDType(dtype: DType): boolean {
  return dtype === "timestamp_ms" || dtype === "timestamp_us" || dtype === "timestamp_ns";
}

export function isNumericDType(dtype: DType): boolean {
  return (
    dtype === "int8" ||
    dtype === "int16" ||
    dtype === "int32" ||
    dtype === "uint8" ||
    dtype === "uint16" ||
    dtype === "uint32" ||
    dtype === "int64" ||
    dtype === "uint64" ||
    dtype === "float32" ||
    dtype === "float64"
  );
}

/** Best-effort human label, e.g. "timestamp[us, America/Los_Angeles]". */
export function dtypeLabel(d: FieldDescriptor): string {
  if (isTimestampDType(d.dtype)) {
    const unit = d.dtype.slice("timestamp_".length);
    return d.timezone ? `timestamp[${unit}, ${d.timezone}]` : `timestamp[${unit}]`;
  }
  if (d.dtype === "list") return `list<${d.item && isNestedType(d.item.arrowType) ? dtypeLabel(d.item) : d.itemDType}>`;
  if (d.dtype === "struct") return `struct<${(d.structFields ?? []).map((f) => `${f.name}: ${dtypeLabel(f)}`).join(", ")}>`;
  if (d.dtype === "decimal128") return `decimal128(${d.precision}, ${d.scale})`;
  if (d.mapKey && d.mapValue) return `map<${dtypeLabel(d.mapKey)}, ${dtypeLabel(d.mapValue)}>`;
  if (d.dtype === "dictionary") return "dictionary<utf8>";
  return d.dtype;
}

export type { Vector };
