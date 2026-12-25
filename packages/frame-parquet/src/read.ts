/**
 * Parquet -> Frame read path (issue #20).
 *
 * Genuine pushdown: `columns`/`filter` are passed straight through to
 * hyparquet's own `parquetReadObjects`, which does statistics-based
 * row-group skipping for `filter` and never fetches column chunks outside
 * `columns` — see docs/spikes/parquet-bakeoff.md §3 for how this was
 * measured (599 KB vs 8.4 MB), and test/pushdown.test.ts for the analogous
 * proof against this package's own `readParquetFile`, not just hyparquet in
 * isolation.
 *
 * `compressors` (from hyparquet-compressors) is passed UNCONDITIONALLY —
 * core hyparquet throws `parquet unsupported compression codec: ZSTD`
 * without it, and every file this package reads should transparently handle
 * zstd input regardless of what codec produced it (this is a read-side
 * concern, distinct from write.ts's zstd-compressor footgun).
 *
 * A quirk NOT called out in docs/spikes/parquet-bakeoff.md (found while
 * building this package, not just in the spike): hyparquet's DEFAULT
 * `timestampFromMilliseconds`/`timestampFromMicroseconds` parsers convert to
 * a JS `Date` — silently truncating microsecond precision, exactly the
 * lossy-`Date` sharp edge frame-arrow's own access.ts (`timestampExactAt`)
 * was built to route around. `READ_PARSERS` below overrides those two
 * parsers to identity functions so timestamp columns come back as the raw
 * exact BigInt epoch value (in the column's own unit), matching int64's own
 * BigInt convention and frame-arrow's own precision-exactness policy — never
 * handed a lossy `Date` in the first place. The nanosecond and DATE parsers are
 * identity functions for the same reason: a DATE cell is its stored day count.
 * Footer statistics go through these parsers too, so a `filter` on such a
 * column compares (and skips row groups) in the same stored unit.
 *
 * `READ_PARSERS` is a FULLY populated `ParquetParsers`, not a partial
 * override — a second quirk, also found while building this package: while
 * `parquetMetadataAsync` cleanly merges a partial `parsers` option with
 * hyparquet's own defaults, `parquetReadObjects`'s underlying row-group
 * reader (hyparquet's `rowgroup.js`, `readRowGroup`) computes that same
 * merge and then immediately clobbers it with `...options` (which still
 * carries the ORIGINAL, unmerged `parsers` object) — so a partial override
 * reaches column decoding unmerged, and `parsers.stringFromBytes` (needed
 * for every utf8 column) ends up `undefined`. Supplying a complete object
 * sidesteps that clobber entirely. The parsers below that this
 * package's v1 dtype set never actually reaches (JSON/GEOMETRY/GEOGRAPHY/
 * UUID all throw at the schema.ts mapping step before a read is even
 * attempted) throw defensively rather than being silently wrong if that
 * invariant is ever violated by a future change.
 *
 * hyparquet hands back plain JS objects (row-oriented via
 * `parquetReadObjects`), not Arrow — this function does the one conversion
 * pass into Arrow vectors that costs the ~33% read-time premium documented
 * in the spike (§5), accepted at frame scale. A columnar `onChunk`-based
 * path would avoid the row<->column transpose, but `filter` requires
 * `rowFormat: 'object'` in hyparquet and `onChunk` is explicitly NOT
 * filtered (per hyparquet's own docs) — using row objects throughout keeps
 * filter+projection+conversion in one straightforward, correct pass rather
 * than reimplementing hyparquet's own row assembly for the onChunk path.
 */
import { DataType, type Field, type Vector } from "apache-arrow";
import {
  asyncBufferFromFile,
  type AsyncBuffer,
  type FileMetaData,
  type SchemaTree,
  parquetMetadataAsync,
  parquetReadObjects,
  parquetSchema,
  type ParquetParsers,
  type ParquetQueryFilter,
} from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { Frame } from "@johnhenry/math-plus-frame-arrow";
import { withoutNullMatches } from "./filter.ts";
import { arrowTypeFor, isDecimal, mapNamedColumns, topLevelColumnNames } from "./schema.ts";
import { buildVector, tableOf } from "./vector-build.ts";

/** See this module's doc comment for why this is a complete `ParquetParsers`. */
const utf8Decoder = new TextDecoder();

function unreachableParser(kind: string): () => never {
  return () => {
    throw new Error(`@johnhenry/math-plus-frame-parquet: ${kind} columns are not supported in v1 (should have thrown earlier, at schema mapping)`);
  };
}

/**
 * The metadata to read rows with: the file's own, minus the MAP and DECIMAL annotations in the columns `names`. hyparquet
 * turns an annotated map into an object, which makes every key a string, puts integer-like keys first and keeps only
 * the last of repeated keys, and an annotated decimal into a rounded `number`. Without the annotation a map arrives
 * as what it is on disk, a struct with one repeated
 * group of keys and values, and a decimal as its unscaled integer or its bytes. {@link fromStored} converts both.
 */
function withoutAnnotations(metadata: FileMetaData, tree: SchemaTree, names: ReadonlySet<string>): FileMetaData {
  const inside = tree.children.flatMap((c) => new Array<boolean>(c.count).fill(names.has(c.element.name))); // per element
  const schema = metadata.schema.map((e, i) => {
    if (!inside[i - 1]) return e;
    if (e.converted_type === "MAP") return { ...e, converted_type: undefined };
    return isDecimal(e) ? { ...e, converted_type: undefined, logical_type: undefined } : e;
  });
  return { ...metadata, schema };
}

/** The name that stands for a column or field called `__proto__` while hyparquet reads: it collects the values in plain
 * objects, which cannot hold that name (issue #240). No column or field of the file has this name already. */
function standInFor(metadata: FileMetaData): (name: string) => string {
  let standIn = "proto";
  while (metadata.schema.some((e) => e.name === standIn)) standIn += "_";
  return (name) => (name === "__proto__" ? standIn : name);
}

function withNames(metadata: FileMetaData, nameOf: (name: string) => string): FileMetaData {
  if (!metadata.schema.some((e) => nameOf(e.name) !== e.name)) return metadata;
  return {
    ...metadata,
    schema: metadata.schema.map((e) => ({ ...e, name: nameOf(e.name) })),
    row_groups: metadata.row_groups.map((group) => ({
      ...group,
      columns: group.columns.map((c) => ({ ...c, meta_data: c.meta_data && { ...c.meta_data, path_in_schema: c.meta_data.path_in_schema.map(nameOf) } })),
    })),
  };
}

function filterWithNames(filter: ParquetQueryFilter, nameOf: (name: string) => string): ParquetQueryFilter {
  return Object.fromEntries(
    Object.entries(filter).map(([key, value]) => [
      key.split(".").map(nameOf).join("."),
      ["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.map((f) => filterWithNames(f, nameOf)) : value,
    ]),
  ) as ParquetQueryFilter;
}

/** The top-level columns a hyparquet filter reads. */
function filterColumns(filter: ParquetQueryFilter): string[] {
  return Object.entries(filter).flatMap(([key, value]) =>
    ["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.flatMap(filterColumns) : [key.split(".")[0] as string],
  );
}

const holdsAnnotated = (type: DataType): boolean => DataType.isMap(type) || DataType.isDecimal(type) || (type.children ?? []).some((f: Field) => holdsAnnotated(f.type));

const holdsProto = (type: DataType): boolean => (type.children ?? []).some((f: Field) => f.name === "__proto__" || holdsProto(f.type));

/** `value`, a cell of type `type` as hyparquet assembled it from {@link withoutAnnotations}'s schema, with every map in
 * it as `[key, value]` pairs, every decimal as its unscaled integer and every field under its own name. */
function fromStored(value: unknown, type: DataType, nameOf: (name: string) => string): unknown {
  if (value === null || value === undefined || !(holdsAnnotated(type) || holdsProto(type))) return value;
  if (DataType.isDecimal(type)) {
    const unscaled =
      value instanceof Uint8Array
        ? BigInt.asIntN(8 * value.length, value.reduce((n, byte) => (n << 8n) | BigInt(byte), 0n))
        : BigInt(value as number | bigint);
    const limit = 10n ** BigInt(type.precision);
    if (unscaled >= limit || unscaled <= -limit) {
      throw new RangeError(`a value does not fit in DECIMAL(${type.precision}, ${type.scale}), the type the file declares`);
    }
    return unscaled;
  }
  if (DataType.isList(type)) return (value as unknown[]).map((v) => fromStored(v, (type.children[0] as Field).type, nameOf));
  if (DataType.isStruct(type)) {
    const cell = value as Record<string, unknown>;
    return Object.fromEntries((type.children as Field[]).map((f) => [f.name, fromStored(cell[nameOf(f.name)], f.type, nameOf)]));
  }
  const [keyField, valueField] = ((type.children[0] as Field).type as DataType).children as [Field, Field];
  const [entries] = Object.values(value as Record<string, Record<string, unknown>[]>); // the only child of the MAP group
  return (entries ?? []).map((entry) => {
    const [key, item] = Object.values(entry);
    return [fromStored(key, keyField.type, nameOf), fromStored(item, valueField.type, nameOf)];
  });
}

/** Exported so scan-lazy.ts's schema-only metadata fetch uses the exact same
 * parsers as the real row read that follows it later (e.g. timestamp
 * statistics in the footer decode consistently either way), even though
 * that call never reaches a `filter` that would actually need them. */
export const READ_PARSERS: ParquetParsers = {
  timestampFromMilliseconds: (millis: bigint) => millis,
  timestampFromMicroseconds: (micros: bigint) => micros,
  timestampFromNanoseconds: (nanos: bigint) => nanos,
  dateFromDays: (days: number) => days,
  stringFromBytes: (bytes: Uint8Array) => bytes && utf8Decoder.decode(bytes),
  jsonFromBytes: unreachableParser("JSON"),
  geometryFromBytes: unreachableParser("GEOMETRY"),
  geographyFromBytes: unreachableParser("GEOGRAPHY"),
  uuidFromBytes: unreachableParser("UUID"),
};

export interface ReadParquetOptions {
  /** Column projection — only these columns are fetched from disk. Default: all columns. */
  readonly columns?: readonly string[];
  /** Mongo-style filter ($gt/$gte/$lt/$lte/$eq/$ne/$in/$nin/$and/$or/$not); drives hyparquet's
   * statistics-based row-group skipping. See hyparquet's own docs for the full operator set. */
  readonly filter?: ParquetQueryFilter;
  /** Passthrough to hyparquet's `parquetMetadataAsync` — how many bytes to
   * speculatively fetch for the footer in one round trip (default 512 KiB,
   * hyparquet's own default, tuned for remote/HTTP sources). Files smaller
   * than this fetch their ENTIRE contents as part of "parsing metadata" —
   * harmless for small local files, but worth lowering for small remote
   * files or when precisely measuring I/O (see test/pushdown.test.ts). */
  readonly initialFetchSize?: number;
}

/**
 * Core read path over hyparquet's `AsyncBuffer` abstraction rather than a
 * file path — works with any hyparquet-compatible source (local file via
 * `asyncBufferFromFile`, a URL via `asyncBufferFromUrl`, or an in-memory
 * buffer via a small manual wrapper), which keeps frame-parquet
 * engine-agnostic per the spike's own recommendation. It's also what makes
 * the pushdown-is-real proof possible: test/pushdown.test.ts wraps a real
 * file's AsyncBuffer to count bytes fetched and calls this exact function,
 * not a reimplementation of it.
 */
export async function readParquetFile(file: AsyncBuffer, options: ReadParquetOptions = {}): Promise<Frame> {
  const metadata = await parquetMetadataAsync(file, {
    parsers: READ_PARSERS,
    initialFetchSize: options.initialFetchSize,
  });
  const tree = parquetSchema(metadata);
  const allNames = topLevelColumnNames(tree);

  let wantedNames = allNames;
  if (options.columns) {
    const allNameSet = new Set(allNames);
    for (const name of options.columns) {
      if (!allNameSet.has(name)) {
        throw new Error(`readParquet: no such column "${name}" (available: ${allNames.join(", ")})`);
      }
    }
    wantedNames = [...options.columns];
  }
  const twice = options.filter && allNames.find((name, i) => allNames.indexOf(name) !== i);
  if (twice !== undefined) {
    throw new Error(`readParquet: \`filter\` cannot be used on a file with more than one column called "${twice}"`);
  }
  // Only the actually-requested columns are dtype-mapped (and can throw
  // UnsupportedParquetTypeError) — a column that's pruned away by `columns`
  // is never even inspected, same pruning philosophy as frame-arrow itself.
  const columnSchemas = mapNamedColumns(tree, wantedNames);

  const annotated = new Set(columnSchemas.filter((c) => holdsAnnotated(arrowTypeFor(c))).map((c) => c.name));
  const refused = options.filter && filterColumns(options.filter).find((name) => annotated.has(name));
  if (refused !== undefined) {
    throw new Error(`readParquet: \`filter\` cannot be used on column "${refused}", which holds a map or a decimal; read it and filter the rows instead`);
  }

  const nameOf = standInFor(metadata);
  const rows = (await parquetReadObjects({
    file,
    metadata: withNames(withoutAnnotations(metadata, tree, annotated), nameOf),
    compressors, // unconditional — see module doc
    parsers: READ_PARSERS,
    columns: options.columns?.map(nameOf),
    filter: options.filter && filterWithNames(withoutNullMatches(options.filter), nameOf),
  })) as Record<string, unknown>[];

  const vectors = new Map<string, Vector>();
  for (const col of columnSchemas) {
    const type = arrowTypeFor(col);
    const n = rows.length;
    const values: unknown[] = new Array(n);
    try {
      for (let i = 0; i < n; i++) {
        const v = rows[i]?.[nameOf(col.name)];
        // Normalize hyparquet's undefined-for-null quirk (upstream #168, seen on
        // optional nested fields; guarded here unconditionally, cheaply, for any
        // column) before it ever reaches Arrow vector construction.
        values[i] = v === undefined ? null : fromStored(v, type, nameOf);
      }
    } catch (e) {
      throw new RangeError(`readParquet: column "${col.name}": ${(e as Error).message}`, { cause: e });
    }
    vectors.set(col.name, buildVector(values, type));
  }
  return Frame.fromArrow(tableOf(vectors, columnSchemas.length > 0 || options.filter ? rows.length : Number(metadata.num_rows)));
}

/** Read a local Parquet file into a Frame, with genuine columns/filter pushdown. */
export async function readParquet(path: string, options: ReadParquetOptions = {}): Promise<Frame> {
  const file = await asyncBufferFromFile(path);
  return readParquetFile(file, options);
}
