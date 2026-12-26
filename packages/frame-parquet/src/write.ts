/**
 * Frame -> Parquet write path (issue #20; list/struct support added in #30).
 *
 * ## The zstd footgun — how this package resolves it
 *
 * docs/spikes/parquet-bakeoff.md §4 verified that hyparquet-writer's
 * `codec: 'ZSTD'` WITHOUT a registered compressor does not throw — it
 * silently writes bytes labeled ZSTD that are actually uncompressed
 * (`compressors[codec]?.(pageBytes) ?? pageBytes`, hyparquet-writer's
 * src/datapage.js and src/dictionary.js), and pyarrow then fails to read it
 * ("Unknown frame descriptor"). `hyparquet-compressors` cannot help on
 * write — it bundles `fzstd`, decompression-only.
 *
 * This package resolves it with option (a) from the task: a REAL zstd
 * compressor, wired in via `@hpcc-js/wasm-zstd` (see zstd.ts's module doc
 * for why that package specifically, over `@bokuweb/zstd-wasm` /
 * `@foxglove/wasm-zstd`). `compression: "zstd"` therefore actually works —
 * verified against `pyarrow.parquet.read_table` in test/write.test.ts, not
 * just round-tripped through frame-parquet's own reader (self-consistency
 * isn't proof of a valid Parquet file).
 *
 * As defense in depth (in case a future refactor ever removes the zstd
 * wiring, or a caller somehow reaches this code with an unrecognized codec
 * string despite the TS type), `writeCodec` is validated at this module's
 * boundary against an explicit allow-list — "snappy" | "zstd" |
 * "uncompressed" — and anything else throws a clear error rather than being
 * passed through to hyparquet-writer's `codec` option unchecked.
 *
 * ## Dtype coverage
 *
 * Same v1 scope as the read path (see schema.ts's module doc): bool, all
 * int/uint widths, int64/uint64, float32/64, utf8, date32 (DATE),
 * timestamp_ms/us/ns, decimal128 (DECIMAL in 16 bytes). Nanoseconds have no legacy converted type, so they carry
 * a logical TIMESTAMP annotation, whose UTC flag is set when the column has a
 * timezone. "dictionary"
 * columns are written as plain STRING data (Parquet's own dictionary
 * encoding is an internal, automatic optimization hyparquet-writer applies
 * to STRING columns on its own when it shrinks the encoded size — there's
 * no separate "write this as a logical dictionary type" concept in
 * Parquet, so no special-casing is needed beyond emitting plain strings).
 *
 * "list"/"struct" columns (issue #30) map to a standard Parquet LIST
 * (3-level list/element convention) or a STRUCT group, and "map" to a MAP
 * group, also one inside the other. Nulls at every
 * level (null list vs. empty list vs. a null element; null struct vs. a
 * struct with a null field) fall straight out of hyparquet-writer's own
 * dremel encoder (`encodeNestedValues`) given a correctly-shaped explicit
 * schema and `Series.toArray()`'s already-null-preserving plain nested JS
 * values — this module doesn't reassemble or reinterpret nesting itself,
 * only builds the schema. A Frame cannot hold more than two nesting levels
 * (frame-arrow's dtype.ts).
 *
 * hyparquet-writer's `schemaOverrides` mechanism (used below for
 * int8/16, uint8/16/32/64, timestamp_us/ns and date32) explicitly rejects nested
 * (`num_children`-bearing) overrides ("schema override does not support
 * nested types", hyparquet-writer's src/schema.js) — so once any column
 * needs a LIST/STRUCT subtree, the whole explicit `schema` array is built by
 * hand in {@link writeParquetBuffer} instead of going through
 * `schemaFromColumnData`'s override slot for those columns (plain
 * auto-typed columns still reuse `schemaFromColumnData` per-column, so their
 * type inference isn't reimplemented here).
 */
import { writeFile } from "node:fs/promises";
// @ts-ignore -- the same path from src/ and dist/; with resolveJsonModule, tsc refuses a file outside src/
import pkg from "../package.json" with { type: "json" };
import { ByteWriter, ParquetWriter, schemaFromColumnData } from "hyparquet-writer";
import type { ColumnSource, SchemaElement } from "hyparquet-writer";
import type { DType, FieldDescriptor, Frame, Series } from "@johnhenry/math-plus-frame-arrow";
import { type Compressor, zstdCompressor } from "./zstd.ts";

/** Write-side compressor map — see zstd.ts's doc comment for why this is
 * redeclared locally rather than imported from hyparquet-writer. */
type Compressors = Partial<Record<"UNCOMPRESSED" | "SNAPPY" | "GZIP" | "LZO" | "BROTLI" | "LZ4" | "ZSTD" | "LZ4_RAW", Compressor>>;

export type WriteCodec = "snappy" | "zstd" | "uncompressed";
const SUPPORTED_CODECS: readonly WriteCodec[] = ["snappy", "zstd", "uncompressed"];

export interface WriteParquetOptions {
  /** Compression codec. Default "snappy" (universally readable by pyarrow with zero setup).
   * "zstd" is real (see module doc); "uncompressed" writes raw pages. Any other value throws. */
  readonly compression?: WriteCodec;
  /** Target rows per row group. Passed straight through to hyparquet-writer's `rowGroupSize`. */
  readonly rowGroupSize?: number;
}

const HYPARQUET_CODEC: Record<WriteCodec, "SNAPPY" | "ZSTD" | "UNCOMPRESSED"> = {
  snappy: "SNAPPY",
  zstd: "ZSTD",
  uncompressed: "UNCOMPRESSED",
};

interface FieldPlan {
  readonly column: ColumnSource;
  readonly override?: SchemaElement;
  /** For "list"/"struct" columns: the whole flattened subtree (column node
   * itself plus its descendants, preorder) — hyparquet-writer's `override`
   * slot (above) can't carry `num_children`, so these are spliced into the
   * final explicit `schema` array by hand in {@link writeParquetBuffer}. */
  readonly overrideSubtree?: readonly SchemaElement[];
}

/** Build the flat (non-nested) SchemaElement for one scalar DType — shared by
 * the top-level scalar-override cases in {@link planField} and by the
 * list-item/struct-field leaves in {@link schemaElements}, which need the exact
 * same per-leaf type mapping further down. */
function scalarSchemaElement(name: string, { dtype, nullable, timezone, precision, scale }: FieldDescriptor): SchemaElement {
  const repetition_type = nullable ? "OPTIONAL" : "REQUIRED";
  switch (dtype) {
    case "bool":
      return { name, type: "BOOLEAN", repetition_type };
    case "int32":
      return { name, type: "INT32", repetition_type };
    case "int64":
      return { name, type: "INT64", repetition_type };
    case "float32":
      return { name, type: "FLOAT", repetition_type };
    case "float64":
      return { name, type: "DOUBLE", repetition_type };
    case "utf8":
    case "dictionary":
      return { name, type: "BYTE_ARRAY", converted_type: "UTF8", repetition_type };
    case "timestamp_ms":
      return { name, type: "INT64", converted_type: "TIMESTAMP_MILLIS", repetition_type };
    case "timestamp_us":
      return { name, type: "INT64", converted_type: "TIMESTAMP_MICROS", repetition_type };
    case "timestamp_ns":
      return {
        name,
        type: "INT64",
        logical_type: { type: "TIMESTAMP", isAdjustedToUTC: Boolean(timezone), unit: "NANOS" },
        repetition_type,
      };
    case "date32":
      return { name, type: "INT32", converted_type: "DATE", repetition_type };
    case "decimal128":
      return {
        name,
        type: "FIXED_LEN_BYTE_ARRAY",
        type_length: DECIMAL_BYTES,
        logical_type: { type: "DECIMAL", precision: precision ?? 38, scale: scale ?? 0 },
        precision,
        scale,
        repetition_type,
      };
    case "uint64":
      return { name, type: "INT64", converted_type: "UINT_64", repetition_type };
    case "int8":
      return { name, type: "INT32", converted_type: "INT_8", repetition_type };
    case "int16":
      return { name, type: "INT32", converted_type: "INT_16", repetition_type };
    case "uint8":
      return { name, type: "INT32", converted_type: "UINT_8", repetition_type };
    case "uint16":
      return { name, type: "INT32", converted_type: "UINT_16", repetition_type };
    case "uint32":
      return { name, type: "INT32", converted_type: "UINT_32", repetition_type };
    case "list":
    case "struct":
    case "map":
      throw new Error(`writeParquet: "${name}" is a ${dtype}, not a scalar`); // schemaElements() handles these
    default: {
      const exhaustive: never = dtype;
      throw new Error(`writeParquet: unhandled scalar dtype "${exhaustive as string}"`);
    }
  }
}

/** The schema elements of one field, preorder. A list is the standard Parquet 3-level LIST convention: `optional|required
 * group <name> (LIST) { repeated group list { optional|required <item> element; } }` — same shape hyparquet-writer's own
 * VARIANT array-shredding builds (src/schema.js's `buildVariantTypedValue`) and what pyarrow/hyparquet recognize as
 * list-like on read. A struct is a plain group of its fields. A map is the standard MAP group, one
 * repeated `key_value` group of a required key and a value. Items, fields and values may be nested themselves. */
function schemaElements(name: string, field: FieldDescriptor): readonly SchemaElement[] {
  const repetition_type = field.nullable ? "OPTIONAL" : "REQUIRED";
  if (field.dtype === "list") {
    if (!field.item) throw new Error(`writeParquet: list "${name}" is missing its item description`);
    return [
      { name, converted_type: "LIST", repetition_type, num_children: 1 },
      { name: "list", repetition_type: "REPEATED", num_children: 1 },
      ...schemaElements("element", field.item),
    ];
  }
  if (field.dtype === "struct") {
    const { structFields } = field;
    if (!structFields) throw new Error(`writeParquet: struct "${name}" is missing structFields`);
    return [{ name, repetition_type, num_children: structFields.length }, ...structFields.flatMap((sf) => schemaElements(sf.name, sf))];
  }
  if (field.dtype === "map") {
    const { mapKey, mapValue } = field;
    if (!mapKey || !mapValue) throw new Error(`writeParquet: map "${name}" is missing its key or value description`);
    return [
      { name, converted_type: "MAP", repetition_type, num_children: 1 },
      { name: "key_value", repetition_type: "REPEATED", num_children: 2 },
      ...schemaElements("key", { ...mapKey, nullable: false }),
      ...schemaElements("value", mapValue),
    ];
  }
  return [scalarSchemaElement(name, field)];
}

const DECIMAL_BYTES = 16;

const holdsDecimal = (f: FieldDescriptor | undefined): boolean =>
  f !== undefined && (f.dtype === "decimal128" || [f.item, f.mapKey, f.mapValue, ...(f.structFields ?? [])].some(holdsDecimal));

/** `value`, a cell of `field`, with every decimal text in it as the bytes Parquet stores: the unscaled integer,
 * two's complement, high byte first. */
function decimalsToBytes(value: unknown, field: FieldDescriptor | undefined): unknown {
  if (value === null || value === undefined || !field || !holdsDecimal(field)) return value;
  if (field.dtype === "list") return (value as unknown[]).map((v) => decimalsToBytes(v, field.item));
  if (field.dtype === "map") {
    return (value as unknown[][]).map(([k, v]) => [decimalsToBytes(k, field.mapKey), decimalsToBytes(v, field.mapValue)]);
  }
  if (field.structFields) {
    const cell = value as Record<string, unknown>;
    return Object.fromEntries(field.structFields.map((f) => [f.name, decimalsToBytes(cell[f.name], f)]));
  }
  const bytes = new Uint8Array(DECIMAL_BYTES);
  let unscaled = BigInt((value as string).replace(".", "")); // the text always has all of its scale's digits
  for (let i = DECIMAL_BYTES - 1; i >= 0; i--, unscaled >>= 8n) bytes[i] = Number(BigInt.asUintN(8, unscaled));
  return bytes;
}

/**
 * Make the DECIMAL columns of a written, unfinished file correct for every reader. hyparquet-writer takes only a
 * `number` for a column with the legacy DECIMAL annotation, so the values are written without it, and it is added here
 * for readers that know no other. The minimum and maximum are removed: they were found by comparing the bytes as
 * unsigned, which puts negative values last, and a reader would skip row groups that hold matching rows.
 */
function finishDecimals(writer: ParquetWriter): void {
  const leaves = writer.schema.filter((e) => e.type !== undefined); // in the order of a row group's columns
  leaves.forEach((element, k) => {
    if (element.logical_type?.type !== "DECIMAL") return;
    element.converted_type = "DECIMAL";
    for (const { columns } of writer.row_groups) {
      const statistics = columns[k]?.meta_data?.statistics;
      delete statistics?.min_value;
      delete statistics?.max_value;
    }
  });
}

function planField(field: FieldDescriptor, series: Series): FieldPlan {
  const dtype: DType = field.dtype;
  const nullable = field.nullable;
  const name = field.name;
  const values = holdsDecimal(field) ? series.toArray().map((v) => decimalsToBytes(v, field)) : series.toArray();

  switch (dtype) {
    case "bool":
      return { column: { name, data: values, type: "BOOLEAN", nullable } };
    case "int32":
      return { column: { name, data: values, type: "INT32", nullable } };
    case "int64":
      return { column: { name, data: values, type: "INT64", nullable } };
    case "float32":
      return { column: { name, data: values, type: "FLOAT", nullable } };
    case "float64":
      return { column: { name, data: values, type: "DOUBLE", nullable } };
    case "utf8":
    case "dictionary":
      return { column: { name, data: values, type: "STRING", nullable } };
    case "timestamp_ms":
      return { column: { name, data: values, type: "TIMESTAMP", nullable } };
    case "int8":
    case "int16":
    case "uint8":
    case "uint16":
    case "uint32":
    case "uint64":
    case "timestamp_us":
    case "timestamp_ns":
    case "date32":
    case "decimal128":
      return { column: { name, data: values }, override: scalarSchemaElement(name, field) };
    case "list":
    case "struct":
    case "map":
      return { column: { name, data: values }, overrideSubtree: schemaElements(name, field) };
    default: {
      const exhaustive: never = dtype;
      throw new Error(`writeParquet: unhandled dtype "${exhaustive as string}"`);
    }
  }
}

function validateCodec(compression: WriteCodec | undefined): WriteCodec {
  const codec = compression ?? "snappy";
  if (!SUPPORTED_CODECS.includes(codec)) {
    throw new Error(
      `writeParquet: unsupported compression "${codec as string}" — only ${SUPPORTED_CODECS.join(", ")} are ` +
        `supported in v1. (zstd write requires a real WASM zstd compressor, which this package wires in; there is ` +
        `no free-lunch zstd encoder from hyparquet-writer/hyparquet-compressors alone — see write.ts's module doc.)`,
    );
  }
  return codec;
}

/** Serialize a Frame to Parquet bytes. */
export async function writeParquetBuffer(frame: Frame, options: WriteParquetOptions = {}): Promise<Uint8Array> {
  const codec = validateCodec(options.compression);

  const columnData: ColumnSource[] = [];
  const schemaOverrides = Object.create(null) as Record<string, SchemaElement>; // a column may be called "constructor"
  const nestedSubtrees = new Map<string, readonly SchemaElement[]>();
  for (const field of frame.schema) {
    const series = frame.getSeries(field.name);
    const { column, override, overrideSubtree } = planField(field, series);
    columnData.push(column);
    if (override) schemaOverrides[field.name] = override;
    if (overrideSubtree) nestedSubtrees.set(field.name, overrideSubtree);
  }

  let compressors: Compressors | undefined;
  if (codec === "zstd") {
    compressors = { ZSTD: await zstdCompressor() };
  }

  // hyparquet-writer's parquetWrite() throws "cannot provide both schema and
  // columnData type" if any columnData entry still carries a `type`/`nullable`
  // once an explicit `schema` is passed (src/write.js) — which happens for
  // every write that has at least one int8/int16/uint8/uint16/uint32/
  // uint64/timestamp_us/timestamp_ns/date32/list/struct column (the dtypes that need an explicit schema
  // entry). schemaFromColumnData({ columnData, schemaOverrides }) already
  // computes a full SchemaElement for every column (override or
  // auto-detected-from-type), so once we go explicit we strip type/nullable
  // from ALL columns and rely entirely on the computed `schema`.
  let schema: SchemaElement[] | undefined;
  let writeColumnData = columnData;
  const hasNested = nestedSubtrees.size > 0;
  if (hasNested) {
    // schemaFromColumnData's schemaOverrides slot rejects nested overrides
    // outright (see this module's doc comment) — build the whole explicit
    // schema by hand: one flat element (scalar override) or subtree
    // (list/struct) per column, in original column order, or — for plain
    // columns that need neither — reuse schemaFromColumnData on that single
    // column alone so its existing type-inference logic (from the column's
    // own already-set `type`/`nullable`, per planField's scalar cases) isn't
    // duplicated here.
    const parts: SchemaElement[] = [];
    for (const col of columnData) {
      const subtree = nestedSubtrees.get(col.name);
      const override = schemaOverrides[col.name];
      if (subtree) {
        parts.push(...subtree);
      } else if (override) {
        parts.push(override);
      } else {
        const [, autoElement] = schemaFromColumnData({ columnData: [col] });
        parts.push(autoElement as SchemaElement);
      }
    }
    schema = [{ name: "root", num_children: columnData.length }, ...parts];
    writeColumnData = columnData.map((c) => ({ name: c.name, data: c.data }));
  } else if (Object.keys(schemaOverrides).length > 0) {
    schema = schemaFromColumnData({ columnData, schemaOverrides });
    writeColumnData = columnData.map((c) => ({ name: c.name, data: c.data }));
  }

  const target = new ByteWriter();
  const writer = new ParquetWriter({
    writer: target,
    createdBy: `math-plus-frame-parquet version ${pkg.version}`, // not "hyparquet": see withoutWrongBounds in bounds.ts
    schema: schema ?? schemaFromColumnData({ columnData }),
    codec: HYPARQUET_CODEC[codec],
    compressors,
  });
  writer.write({ columnData: writeColumnData, rowGroupSize: options.rowGroupSize });
  finishDecimals(writer);
  writer.finish();
  return new Uint8Array(target.getBuffer());
}

/** Write a Frame to a local Parquet file. */
export async function writeParquet(frame: Frame, path: string, options: WriteParquetOptions = {}): Promise<void> {
  const bytes = await writeParquetBuffer(frame, options);
  await writeFile(path, bytes);
}
