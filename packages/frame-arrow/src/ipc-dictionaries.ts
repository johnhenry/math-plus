/**
 * An Arrow file holds one dictionary per dictionary id, and Arrow's writer throws "The Arrow File format does not support
 * replacement dictionaries" for a second one. The batches of a `concat`, or of a stream, may each have their own (issue
 * #236), so `toIPC` puts the values of those with one id together and renumbers the cells.
 */
import { type Data, DataType, Dictionary, Field, Int32, makeData, RecordBatch, Schema, Struct, Table, Utf8, Vector, vectorFromArray } from "apache-arrow";

interface Merged {
  readonly type: Dictionary;
  readonly dictionary: Vector;
  /** For each of the dictionaries that were merged, the new number of each of its values; null stays null. */
  readonly numbers: ReadonlyMap<Vector, readonly (number | null)[]>;
}

/** Collects the dictionaries under each id, at every nesting level. The ids are those of `type`, which comes from the table's
 * schema: the data of a later batch still has the id of the frame it came from. */
function collect(type: DataType, chunks: readonly Data[], found: Map<number, { type: Dictionary; dictionaries: Set<Vector> }>): void {
  if (DataType.isDictionary(type)) {
    const entry = found.get(type.id) ?? { type, dictionaries: new Set() };
    for (const { dictionary } of chunks) if (dictionary) entry.dictionaries.add(dictionary);
    found.set(type.id, entry);
    return;
  }
  (type.children as Field[] | undefined)?.forEach((f, i) => collect(f.type, chunks.map((c) => c.children[i] as Data), found));
}

function merge(type: Dictionary, dictionaries: ReadonlySet<Vector>): Merged {
  const values = new Map<string, number>();
  let firstSize = 0;
  const numbers = new Map(
    [...dictionaries].map((dictionary, k) => {
      const mapped = Array.from(dictionary as Iterable<string | null>, (value) => {
        if (value === null) return null;
        if (!values.has(value)) values.set(value, values.size);
        return values.get(value) as number;
      });
      if (k === 0) firstSize = values.size;
      return [dictionary, mapped] as const;
    }),
  );
  const { bitWidth, isSigned } = type.indices;
  const indices = values.size > 2 ** (isSigned ? bitWidth - 1 : bitWidth) ? new Int32() : type.indices; // e.g. 100 values in each of two int8 columns
  const isOrdered = type.isOrdered && values.size === firstSize; // values added at the end are not in order
  return { type: new Dictionary(type.dictionary, indices, type.id, isOrdered), dictionary: vectorFromArray([...values.keys()], new Utf8()), numbers };
}

function newType(type: DataType, merged: ReadonlyMap<number, Merged>): DataType {
  if (DataType.isDictionary(type)) return merged.get(type.id)?.type ?? type;
  const fields = (type.children ?? []) as Field[];
  const children = fields.map((f) => newField(f, merged));
  if (children.every((f, i) => f === fields[i])) return type;
  return Object.assign(Object.create(Object.getPrototypeOf(type) as object), type, { children }) as DataType; // a list, struct or map
}

function newField(field: Field, merged: ReadonlyMap<number, Merged>): Field {
  const type = newType(field.type, merged);
  return type === field.type ? field : new Field(field.name, type, field.nullable, field.metadata);
}

/** `chunk` with `type`, which {@link newType} made from `old`. */
function newData(chunk: Data, old: DataType, type: DataType, merged: ReadonlyMap<number, Merged>): Data {
  if (!DataType.isDictionary(old)) {
    if (type === old) return chunk;
    const children = chunk.children.map((c, i) => newData(c, (old.children[i] as Field).type, (type.children[i] as Field).type, merged));
    return chunk.clone(type, chunk.offset, chunk.length, chunk.nullCount, chunk as never, children);
  }
  const into = merged.get(old.id);
  if (!into) return chunk;
  const { length } = chunk;
  const numbers = chunk.dictionary && into.numbers.get(chunk.dictionary);
  const data = new into.type.indices.ArrayType(length) as { [i: number]: number };
  const nullBitmap = new Uint8Array(Math.max(1, Math.ceil(length / 8)));
  let nullCount = 0;
  for (let i = 0; i < length; i++) {
    const number = chunk.getValid(i) ? numbers?.[Number(chunk.values[i])] : null;
    if (number === null || number === undefined) {
      nullCount++;
      continue;
    }
    data[i] = number;
    nullBitmap[i >> 3] = (nullBitmap[i >> 3] as number) | (1 << (i & 7));
  }
  return makeData({ type: into.type, length, nullCount, nullBitmap, data, dictionary: into.dictionary } as never) as Data;
}

/** `table` with one dictionary for each dictionary id. Returns the same table when that is so already. */
export function withSingleDictionaries(table: Table): Table {
  const fields = table.schema.fields as Field[];
  const found = new Map<number, { type: Dictionary; dictionaries: Set<Vector> }>();
  fields.forEach((f, i) => collect(f.type, table.batches.map((b) => b.data.children[i] as Data), found));
  const merged = new Map<number, Merged>();
  for (const [id, { type, dictionaries }] of found) {
    if (dictionaries.size > 1 && DataType.isUtf8(type.dictionary)) merged.set(id, merge(type, dictionaries)); // a Frame supports no other values
  }
  if (merged.size === 0) return table;
  const schema = new Schema(fields.map((f) => newField(f, merged)), table.schema.metadata);
  const batches = table.batches.map((b) => {
    const children = b.data.children.map((c, i) => newData(c as Data, (fields[i] as Field).type, (schema.fields[i] as Field).type, merged));
    return new RecordBatch(schema, makeData({ type: new Struct(schema.fields), length: b.numRows, nullCount: 0, children } as never) as never);
  });
  return new Table(schema, batches);
}
