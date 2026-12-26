/**
 * Parquet SchemaElement -> @johnhenry/math-plus-frame-arrow DType mapping.
 *
 * hyparquet decodes column *values* to plain JS (BigInt for i64, plain
 * strings for BYTE_ARRAY/UTF8 and — see the module doc in read.ts —
 * dictionary-encoded columns too), but it never hands back a "this is an
 * int8 vs int32" width tag: a decoded INT32 value is just a JS `number`.
 * To build a correctly-typed Arrow Table (and therefore a Frame whose
 * `.schema` matches what a human would expect from the source file) this
 * module inspects the *metadata* (`ParquetType` + `converted_type`/
 * `logical_type`) directly, once per column, via `parquetSchema()`'s
 * SchemaTree.
 *
 * v1 scope, deliberately narrow (mirrors frame-arrow's own dtype.ts, which
 * throws loudly on anything past its declared v1 set rather than silently
 * mishandling it — docs/spikes/parquet-bakeoff.md's "Open risks" #1 flags
 * hyparquet's format coverage as broad-but-not-exhaustive, so this boundary
 * matters doubly here):
 *
 * - Supported leaf types: BOOLEAN, INT32 (+INT_8/INT_16/UINT_8/UINT_16/
 *   UINT_32 converted/logical annotations, and DATE as `date32`), INT64
 *   (+TIMESTAMP_MILLIS/TIMESTAMP_MICROS, nanosecond TIMESTAMP as
 *   `timestamp_ns`, and UINT_64 as `uint64`), DECIMAL of up to 38 digits
 *   in INT32, INT64 or FIXED_LEN_BYTE_ARRAY as `decimal128`, FLOAT, DOUBLE, BYTE_ARRAY decoded as UTF8 (hyparquet's
 *   default `utf8: true` read option, which this package always sets).
 * - Supported group types (issue #30, follow-up to #20): a Parquet LIST
 *   column following the standard 3-level list/element repetition
 *   convention (`optional group name (LIST) { repeated group list {
 *   optional|required <leaf> element; } }` — legacy `converted_type: 'LIST'`
 *   and the newer `logical_type: { type: 'LIST' }` annotation are both
 *   recognized, matching what real writers emit) maps to frame-arrow's
 *   `list<T>` DType, and a STRUCT group (any group that isn't LIST/MAP)
 *   maps to `struct<...>`, and a MAP group maps to `map<...>`, whose cells
 *   are arrays of `[key, value]` pairs (see read.ts for why). Nulls at
 *   every level — null list vs. empty list vs. a null element inside a
 *   non-null list; null struct vs. a struct with a null field — round-trip
 *   exactly, since hyparquet has already done the dremel repetition/
 *   definition-level reconstruction into plain nested JS arrays/objects by
 *   the time this package sees a row (see read.ts's module doc); this module
 *   only has to get the *type* right, not reassemble the nesting itself.
 *   One of these inside another (list<struct>, struct<list>, list<list>,
 *   struct<struct>, map<string, list>) works the same way (issue #174). A third level throws
 *   {@link UnsupportedParquetTypeError} here, naming the column, because
 *   frame-arrow has the same limit (see its dtype.ts).
 * - Deferred, throws {@link UnsupportedParquetTypeError}: INT96, TIME/JSON/BSON/ENUM/UUID/
 *   FLOAT16/GEOMETRY/GEOGRAPHY/VARIANT converted or logical types.
 *
 * Dictionary-encoded parquet columns are NOT surfaced as frame-arrow's
 * `"dictionary"` DType — hyparquet materializes them to plain strings with
 * no signal in the schema that they were dictionary-encoded on disk (it's a
 * page-level *encoding*, not a schema-level property), so they come back as
 * plain `"utf8"` Frame columns. Documented v1 simplification, matches the
 * spike's own recommendation.
 */
import {
  Bool,
  type DataType,
  DateDay,
  Decimal,
  Field,
  Float32,
  Float64,
  Int16,
  Int32,
  Int64,
  Int8,
  List,
  Map_,
  Struct,
  TimestampMicrosecond,
  TimestampMillisecond,
  TimestampNanosecond,
  Uint16,
  Uint32,
  Uint64,
  Uint8,
  Utf8,
} from "apache-arrow";
import type { SchemaElement, SchemaTree } from "hyparquet";
import type { DType } from "@johnhenry/math-plus-frame-arrow";
import { mayBeGeometry } from "./geometry.ts";

export class UnsupportedParquetTypeError extends TypeError {
  constructor(columnName: string, detail: string) {
    super(
      `column "${columnName}" has a Parquet type @johnhenry/math-plus-frame-parquet v1 does not support: ${detail}. ` +
        `Cast or drop this column (e.g. in pyarrow) before reading it, or select around it.`,
    );
    this.name = "UnsupportedParquetTypeError";
  }
}

export interface ParquetColumnType {
  readonly dtype: DType;
  readonly timezone?: string | null;
  /** Total digits and fraction digits; only set for dtype "decimal128". */
  readonly precision?: number;
  readonly scale?: number;
  /** For dtype "list"/"struct"/"map" only: the exact Arrow `List`/`Struct`/`Map_` DataType
   * computed during schema mapping. Unlike the flat scalar dtypes, these
   * can't be rebuilt generically from a dtype tag alone (the item type/struct
   * fields matter) — {@link arrowTypeFor} just returns this precomputed value
   * rather than trying to reconstruct it. */
  readonly nestedArrowType?: DataType;
}

/** Whether a column has the legacy DECIMAL annotation, the logical one, or both. */
export const isDecimal = (e: SchemaElement): boolean => e.converted_type === "DECIMAL" || e.logical_type?.type === "DECIMAL";

/** A DECIMAL column of at most 38 digits, whatever physical type holds its unscaled integer. */
function mapDecimal(element: SchemaElement): ParquetColumnType {
  const logical = element.logical_type?.type === "DECIMAL" ? element.logical_type : undefined;
  const precision = element.precision ?? logical?.precision ?? 0;
  const scale = element.scale ?? logical?.scale ?? 0;
  if (precision < 1 || precision > 38 || scale < 0 || scale > precision) {
    throw new UnsupportedParquetTypeError(element.name, `DECIMAL(${precision}, ${scale}): only up to 38 digits are supported`);
  }
  return { dtype: "decimal128", precision, scale };
}

function mapInt32(element: SchemaElement): ParquetColumnType {
  const { converted_type, logical_type, name } = element;
  if (converted_type === "INT_8") return { dtype: "int8" };
  if (converted_type === "INT_16") return { dtype: "int16" };
  if (converted_type === "UINT_8") return { dtype: "uint8" };
  if (converted_type === "UINT_16") return { dtype: "uint16" };
  if (converted_type === "UINT_32") return { dtype: "uint32" };
  if (converted_type === "DATE" || logical_type?.type === "DATE") return { dtype: "date32" };
  if (logical_type?.type === "INTEGER") {
    const { bitWidth, isSigned } = logical_type;
    if (bitWidth === 8) return { dtype: isSigned ? "int8" : "uint8" };
    if (bitWidth === 16) return { dtype: isSigned ? "int16" : "uint16" };
    if (bitWidth === 32) return { dtype: isSigned ? "int32" : "uint32" };
    throw new UnsupportedParquetTypeError(name, `INT32 with logical INTEGER(bitWidth=${bitWidth})`);
  }
  if (converted_type !== undefined && converted_type !== "INT_32") {
    throw new UnsupportedParquetTypeError(name, `INT32 with converted_type ${converted_type} (TIME deferred)`);
  }
  return { dtype: "int32" };
}

function mapInt64(element: SchemaElement): ParquetColumnType {
  const { converted_type, logical_type, name } = element;
  if (converted_type === "TIMESTAMP_MILLIS") return { dtype: "timestamp_ms", timezone: null };
  if (converted_type === "TIMESTAMP_MICROS") return { dtype: "timestamp_us", timezone: null };
  if (logical_type?.type === "TIMESTAMP") {
    const timezone = logical_type.isAdjustedToUTC ? "UTC" : null;
    if (logical_type.unit === "MILLIS") return { dtype: "timestamp_ms", timezone };
    if (logical_type.unit === "MICROS") return { dtype: "timestamp_us", timezone };
    if (logical_type.unit === "NANOS") return { dtype: "timestamp_ns", timezone };
    throw new UnsupportedParquetTypeError(name, `INT64 TIMESTAMP with unit ${logical_type.unit as string}`);
  }
  if (converted_type === "UINT_64") return { dtype: "uint64" };
  if (logical_type?.type === "INTEGER" && logical_type.bitWidth === 64 && !logical_type.isSigned) return { dtype: "uint64" };
  if (converted_type !== undefined && converted_type !== "INT_64") {
    throw new UnsupportedParquetTypeError(name, `INT64 with converted_type ${converted_type}`);
  }
  return { dtype: "int64" };
}

function mapByteArray(element: SchemaElement): ParquetColumnType {
  const { converted_type, logical_type, name } = element;
  if (mayBeGeometry(element)) {
    throw new UnsupportedParquetTypeError(name, 'BYTE_ARRAY without a type, which may be a geometry: the "geo" metadata of the file is not valid JSON');
  }
  if (converted_type === undefined && logical_type === undefined) return { dtype: "utf8" };
  if (converted_type === "UTF8" || logical_type?.type === "STRING") return { dtype: "utf8" };
  throw new UnsupportedParquetTypeError(
    name,
    `BYTE_ARRAY with converted_type=${converted_type ?? "none"}/logical_type=${logical_type?.type ?? "none"} (JSON/BSON/ENUM/DECIMAL/GEOMETRY/GEOGRAPHY/UUID/VARIANT deferred)`,
  );
}

/** Map one leaf (non-group) SchemaElement to a frame-arrow DType, or throw. */
export function mapLeafElement(element: SchemaElement): ParquetColumnType {
  switch (element.type) {
    case "BOOLEAN":
      return { dtype: "bool" };
    case "INT32":
      return isDecimal(element) ? mapDecimal(element) : mapInt32(element);
    case "INT64":
      return isDecimal(element) ? mapDecimal(element) : mapInt64(element);
    case "FLOAT":
      return { dtype: "float32" };
    case "DOUBLE":
      return { dtype: "float64" };
    case "BYTE_ARRAY":
      return mapByteArray(element);
    case "FIXED_LEN_BYTE_ARRAY":
      if (isDecimal(element)) return mapDecimal(element);
    // falls through
    default:
      throw new UnsupportedParquetTypeError(
        element.name,
        `physical type ${element.type ?? "(group)"} (INT96/FIXED_LEN_BYTE_ARRAY deferred)`,
      );
  }
}

/**
 * A Parquet group node is LIST-like when it follows the standard 3-level
 * convention: exactly one REPEATED child ("list"), which itself has exactly
 * one child ("element", the actual item). Only the SHAPE is checked, not the
 * middle/leaf names — the convention doesn't mandate "list"/"element"
 * specifically, and real writers vary (mirrors hyparquet's own internal
 * `isListLike`, which this package deliberately does not import since it
 * lives under hyparquet's `src/` rather than its public `index.js` surface).
 */
export function isListGroup(child: SchemaTree): boolean {
  return child.element.converted_type === "LIST" || child.element.logical_type?.type === "LIST";
}

/** Legacy `MAP_KEY_VALUE` shows up on the *middle* group in some old files,
 * but the outer group (what this function is called with) always carries
 * `converted_type: 'MAP'` and/or `logical_type: { type: 'MAP' }` — checking
 * both covers writers that only emit one. */
export function isMapGroup(child: SchemaTree): boolean {
  return child.element.converted_type === "MAP" || child.element.logical_type?.type === "MAP";
}

/** How many LIST/STRUCT/MAP levels a column may have; the same limit as frame-arrow's (see its dtype.ts). */
const MAX_NESTING = 2;

/** Map a node inside a LIST, STRUCT or MAP group: a leaf, or a group one level further down. */
function mapInnerField(name: string, node: SchemaTree, column: string, depth: number): Field {
  if (node.element.repetition_type === "REPEATED") {
    throw new UnsupportedParquetTypeError(column, `the repeated field "${node.element.name}" outside a LIST or MAP group`);
  }
  const type = node.children.length > 0 ? mapGroupElement(node, column, depth + 1) : mapLeafElement(node.element);
  return new Field(name, arrowTypeFor(type), node.element.repetition_type !== "REQUIRED");
}

/** Map a MAP group, `group <name> (MAP) { repeated group key_value { required <key>; <value>; } }` whatever its inner
 * groups are called, to frame-arrow's `map`. */
function mapMapGroup(node: SchemaTree, column: string, depth: number): ParquetColumnType {
  const middle = node.children[0];
  const [key, value] = middle?.children ?? [];
  if (node.children.length !== 1 || middle?.element.repetition_type !== "REPEATED" || middle.children.length !== 2 || !key || !value) {
    throw new UnsupportedParquetTypeError(column, "a MAP group that is not one repeated group of a key and a value");
  }
  if (key.children.length > 0) throw new UnsupportedParquetTypeError(column, "a MAP group whose key is a list, struct or map");
  // An entry is read as an object: it holds two equal names only once, and JavaScript lists a name such as "1" first.
  const names = Object.keys({ [key.element.name]: 0, [value.element.name]: 0 });
  if (names.length < 2 || names[0] !== key.element.name) {
    throw new UnsupportedParquetTypeError(column, `a MAP group whose key is called "${key.element.name}" and its value "${value.element.name}"`);
  }
  const keyType = mapInnerField("key", key, column, depth).type as DataType;
  const entries = new Struct([new Field("key", keyType, false), mapInnerField("value", value, column, depth)]);
  return { dtype: "map", nestedArrowType: new Map_(new Field("entries", entries, false) as never) };
}

/** Map a group (non-leaf) SchemaElement, a LIST (3-level convention), a MAP or a STRUCT, to frame-arrow's
 * `list`/`map`/`struct` DType, or throw. `column` is the top-level column the error names and `depth` the number of groups around this one. */
function mapGroupElement(node: SchemaTree, column = node.element.name, depth = 0): ParquetColumnType {
  if (depth === MAX_NESTING) {
    throw new UnsupportedParquetTypeError(
      column,
      `"${node.path.join(".")}" is a list, struct or map more than ${MAX_NESTING} levels deep (frame-arrow has the same limit, see its dtype.ts)`,
    );
  }
  if (isMapGroup(node)) return mapMapGroup(node, column, depth);
  if (!isListGroup(node)) {
    const names = node.children.map((field) => field.element.name);
    const twice = names.find((name, i) => names.indexOf(name) !== i);
    if (twice !== undefined) throw new UnsupportedParquetTypeError(column, `two fields of one struct are called "${twice}"`);
    const fields = node.children.map((field) => mapInnerField(field.element.name, field, column, depth));
    return { dtype: "struct", nestedArrowType: new Struct(fields) };
  }
  const middle = node.children[0];
  if (node.children.length !== 1 || !middle || middle.element.repetition_type !== "REPEATED" || middle.children.length !== 1) {
    throw new UnsupportedParquetTypeError(column, "a LIST group not in the standard 3-level list/element repetition convention");
  }
  return { dtype: "list", nestedArrowType: new List(mapInnerField("item", middle.children[0] as SchemaTree, column, depth)) };
}

/** Map a column that is REPEATED itself, without a LIST group around it. The Parquet format has it as a required list of
 * required elements, and hyparquet returns arrays (issue #271). */
function mapRepeated(node: SchemaTree): ParquetColumnType {
  const { name } = node.element;
  if (isListGroup(node) || isMapGroup(node)) throw new UnsupportedParquetTypeError(name, "a LIST or MAP group that is repeated itself");
  const item = node.children.length > 0 ? mapGroupElement(node, name, 1) : mapLeafElement(node.element);
  return { dtype: "list", nestedArrowType: new List(new Field("item", arrowTypeFor(item), false)) };
}

export interface ParquetColumnSchema extends ParquetColumnType {
  readonly name: string;
  readonly nullable: boolean;
}

/** Top-level column names only — never inspects a column's type, so (unlike
 * {@link mapNamedColumns}) it never throws on an unsupported/nested column
 * nobody asked for. Used by read.ts to validate a `columns` option and to
 * default to "all columns" without forcing dtype-mapping (and therefore
 * possibly throwing) on columns that will end up pruned away anyway. */
export function topLevelColumnNames(tree: SchemaTree): string[] {
  return tree.children.map((child) => child.element.name);
}

/**
 * Map exactly the named top-level columns to frame-arrow-typed column
 * descriptors, in the given order. Throws {@link UnsupportedParquetTypeError}
 * for any of THOSE columns that's a LIST/STRUCT/MAP nested too
 * deep, or an otherwise-unsupported leaf type — naming it — but never
 * inspects, and therefore never throws on, a column that isn't in `names`.
 * This mirrors frame-arrow's own pruning philosophy
 * (packages/frame-arrow/src/plan.ts's module doc: "a column that's pruned
 * away is never read, never type-checked, and never throws") at the
 * schema-mapping step, before any row is even read. LIST (standard 3-level
 * convention), STRUCT and MAP groups map to frame-arrow's `list<T>`/
 * `struct<...>`/`map<...>` — see this module's doc comment. A column that is
 * REPEATED without such a group is a `list` too.
 */
export function mapNamedColumns(tree: SchemaTree, names: readonly string[]): ParquetColumnSchema[] {
  return [...new Set(names)].map((name) => {
    const [child, second] = tree.children.filter((c) => c.element.name === name);
    if (!child) throw new Error(`no such column "${name}"`);
    if (second) throw new Error(`the Parquet file has more than one column called "${name}", and a Frame can hold only one; leave it out with \`columns\``);
    if (child.element.repetition_type === "REPEATED") return { name, nullable: false, ...mapRepeated(child) };
    const nullable = child.element.repetition_type !== "REQUIRED";
    return { name, nullable, ...(child.children.length > 0 ? mapGroupElement(child) : mapLeafElement(child.element)) };
  });
}

/**
 * Flatten every top-level field into frame-arrow-typed column descriptors —
 * a convenience wrapper around {@link mapNamedColumns} for full-schema
 * introspection. Unlike the pruned read path in read.ts, this DOES inspect
 * (and can throw on) every column, since "all columns" is exactly what was
 * asked for.
 */
export function mapTopLevelColumns(tree: SchemaTree): ParquetColumnSchema[] {
  return mapNamedColumns(tree, topLevelColumnNames(tree));
}

/**
 * Build the apache-arrow DataType for a ParquetColumnSchema's DType tag.
 * frame-arrow's own `arrowTypeFor` (dtype.ts) isn't part of its public
 * export surface (see index.ts) — this is a small, deliberately-scoped
 * reimplementation covering exactly this package's v1 supported subset
 * (no "dictionary" case, since read.ts/schema.ts never produce that dtype —
 * "list"/"struct" ARE produced, but just return the already-computed
 * {@link ParquetColumnType.nestedArrowType} rather than rebuilding it, since
 * unlike the flat scalar dtypes a list/struct DataType can't be reconstructed
 * from the dtype tag alone).
 */
export function arrowTypeFor(col: ParquetColumnType): DataType {
  switch (col.dtype) {
    case "list":
    case "struct":
    case "map":
      if (!col.nestedArrowType) {
        throw new Error(`frame-parquet arrowTypeFor: dtype "${col.dtype}" is missing its precomputed nestedArrowType`);
      }
      return col.nestedArrowType;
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
    case "timestamp_ms":
      return new TimestampMillisecond(col.timezone ?? null);
    case "timestamp_us":
      return new TimestampMicrosecond(col.timezone ?? null);
    case "timestamp_ns":
      return new TimestampNanosecond(col.timezone ?? null);
    case "date32":
      return new DateDay();
    case "decimal128":
      return new Decimal(col.scale ?? 0, col.precision ?? 38, 128);
    default:
      throw new Error(`frame-parquet arrowTypeFor: unexpected dtype "${col.dtype}" (dictionary is not produced by the read path)`);
  }
}
