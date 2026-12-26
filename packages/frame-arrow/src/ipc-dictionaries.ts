/**
 * An Arrow file holds one dictionary per dictionary id, and Arrow's writer throws "The Arrow File format does not support
 * replacement dictionaries" for a second one. The batches of a `concat`, or of a stream, may each have their own (issue
 * #236), so `toIPC` puts the values of those with one id together and renumbers the cells.
 *
 * Another change of the same columns is made when a table comes in: int64 and uint64 indices become int32, because Arrow
 * JS looks a value up with the index as it is, a bigint, and throws (issue #249). Each batch keeps its dictionary. An index
 * that the dictionary does not have throws there: it would read as "" in one place and as null in another (issue #274).
 */
import { type Data, DataType, Dictionary, Field, Int32, makeData, RecordBatch, Schema, Struct, Table, Utf8, Vector, vectorFromArray } from "apache-arrow";
import { columnToArray } from "./access.ts";

interface Merged {
  readonly type: Dictionary;
  /** Without it each batch keeps its own dictionary and its numbers. */
  readonly dictionary?: Vector;
  /** For each of the dictionaries that were merged, the new number of each of its values; null stays null. */
  readonly numbers?: ReadonlyMap<Vector, readonly (number | null)[]>;
}

/** Collects the dictionaries under each id, at every nesting level. The ids are those of `type`, which comes from the table's
 * schema: the data of a later batch still has the id of the frame it came from. A chunk without rows can lack its children. */
function collect(type: DataType, chunks: readonly Data[], found: Found): void {
  if (DataType.isDictionary(type)) {
    const entry = found.get(type.id) ?? { type, dictionaries: new Set() };
    for (const { dictionary } of chunks) if (dictionary) entry.dictionaries.add(dictionary);
    found.set(type.id, entry);
    return;
  }
  (type.children as Field[] | undefined)?.forEach((f, i) => collect(f.type, chunks.flatMap((c) => c.children?.[i] ?? []), found));
}

function merge(type: Dictionary, dictionaries: ReadonlySet<Vector>): Merged {
  const values = new Map<string, number>();
  let firstSize = 0;
  const numbers = new Map(
    [...dictionaries].map((dictionary, k) => {
      const mapped = (columnToArray(dictionary, "utf8") as (string | null)[]).map((value) => {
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

/** Whether something shows the item `j` of a list or map: nothing defines what the items of a null list hold. */
function isShown(list: Data, j: number, shown: (i: number) => boolean): boolean {
  let [low, high] = [0, list.length];
  while (low < high) {
    const middle = (low + high) >> 1;
    if (Number(list.valueOffsets[middle + 1]) <= j) low = middle + 1;
    else high = middle;
  }
  return low < list.length && Number(list.valueOffsets[low]) <= j && list.getValid(low) && shown(low);
}

/** Throws when a cell of `chunk` has an index that its dictionary does not have. `shown` tells whether a cell is outside
 * every null list, struct or map. */
function requireIndices(chunk: Data, column: string, shown: (i: number) => boolean = () => true): void {
  const { type, length } = chunk;
  if (!DataType.isDictionary(type)) {
    const inner = DataType.isStruct(type) ? (i: number) => chunk.getValid(i) && shown(i) : (j: number) => isShown(chunk, j, shown);
    for (const child of chunk.children ?? []) if (child) requireIndices(child, column, inner);
    return;
  }
  const indices = chunk.values as ArrayLike<number>; // or of bigint
  const size = chunk.dictionary?.length ?? 0;
  for (let i = 0; i < length; i++) {
    const index = indices[i] as number;
    if (!(index >= 0 && index < size) && chunk.getValid(i) && shown(i)) {
      throw new RangeError(`column "${column}": a cell has the dictionary index ${index}, but the dictionary has ${size} values`);
    }
  }
}

/** `chunk` with `type`, which {@link newType} made from `old`. */
function newData(chunk: Data, old: DataType, type: DataType, merged: ReadonlyMap<number, Merged>): Data {
  if (!DataType.isDictionary(old)) {
    if (type === old) return chunk;
    const children = (chunk.children ?? []).map((c, i) => newData(c, (old.children[i] as Field).type, (type.children[i] as Field).type, merged));
    return chunk.clone(type, chunk.offset, chunk.length, chunk.nullCount, chunk as never, children);
  }
  const into = merged.get(old.id);
  if (!into) return chunk;
  const { length } = chunk;
  const numbers = chunk.dictionary && into.numbers?.get(chunk.dictionary);
  const size = chunk.dictionary?.length ?? 0;
  const data = new into.type.indices.ArrayType(length) as { [i: number]: number };
  const nullBitmap = new Uint8Array(Math.max(1, Math.ceil(length / 8)));
  let nullCount = 0;
  for (let i = 0; i < length; i++) {
    const index = Number(chunk.values[i]);
    const isInside = index >= 0 && index < size; // else nothing shows the cell, see requireIndices
    const number = !chunk.getValid(i) || !isInside ? null : into.numbers ? numbers?.[index] : index;
    if (number === null || number === undefined) {
      nullCount++;
      continue;
    }
    data[i] = number;
    nullBitmap[i >> 3] = (nullBitmap[i >> 3] as number) | (1 << (i & 7));
  }
  return makeData({ type: into.type, length, nullCount, nullBitmap, data, dictionary: into.dictionary ?? chunk.dictionary } as never) as Data;
}

type Found = Map<number, { type: Dictionary; dictionaries: Set<Vector> }>;

/** `table` with one dictionary for each dictionary id. Returns the same table when that is so already. */
export const withSingleDictionaries = (table: Table): Table =>
  changed(table, (type, dictionaries) => (dictionaries.size > 1 ? merge(type, dictionaries) : undefined));

/**
 * `table` as a Frame can read it: with int32 in place of int64 and uint64 indices. Returns the same table when it has none.
 * Throws for an index that is not in the dictionary.
 */
export function withReadableIndices(table: Table): Table {
  (table.schema.fields as Field[]).forEach((f, i) => {
    if (holdsDictionary(f.type)) for (const b of table.batches) if (b.data.children[i]) requireIndices(b.data.children[i] as Data, f.name);
  });
  return changed(table, narrow);
}

const holdsDictionary = (type: DataType): boolean => DataType.isDictionary(type) || ((type.children ?? []) as Field[]).some((f) => holdsDictionary(f.type));

/** The same for the schema of a table that is not read yet. */
export function schemaWithInt32Indices(schema: Schema): Schema {
  const found: Found = new Map();
  for (const f of schema.fields as Field[]) collect(f.type, [], found);
  const changes = changesOf(found, narrow);
  return changes.size === 0 ? schema : new Schema((schema.fields as Field[]).map((f) => newField(f, changes)), schema.metadata);
}

function narrow(type: Dictionary, dictionaries: ReadonlySet<Vector>): Merged | undefined {
  if ((type.indices.bitWidth as number) !== 64) return undefined; // Arrow's own type for indices leaves 64 bits out, but a file can have them
  for (const { length } of dictionaries) {
    if (length > 2 ** 31 - 1) throw new Error(`a dictionary column has ${length} different values; a Frame can read at most ${2 ** 31 - 1}`);
  }
  return { type: new Dictionary(type.dictionary, new Int32(), type.id, type.isOrdered) };
}

type Change = (type: Dictionary, dictionaries: ReadonlySet<Vector>) => Merged | undefined;

function changesOf(found: Found, change: Change): Map<number, Merged> {
  const changes = new Map<number, Merged>();
  for (const [id, { type, dictionaries }] of found) {
    const made = DataType.isUtf8(type.dictionary) ? change(type, dictionaries) : undefined; // a Frame supports no other values
    if (made) changes.set(id, made);
  }
  return changes;
}

function changed(table: Table, change: Change): Table {
  const fields = table.schema.fields as Field[];
  const found: Found = new Map();
  fields.forEach((f, i) => collect(f.type, table.batches.flatMap((b) => b.data.children[i] ?? []), found));
  const merged = changesOf(found, change);
  if (merged.size === 0) return table;
  const schema = new Schema(fields.map((f) => newField(f, merged)), table.schema.metadata);
  const batches = table.batches.map((b) => {
    const children = b.data.children.map((c, i) => newData(c as Data, (fields[i] as Field).type, (schema.fields[i] as Field).type, merged));
    return new RecordBatch(schema, makeData({ type: new Struct(schema.fields), length: b.numRows, nullCount: 0, children } as never) as never);
  });
  return new Table(schema, batches);
}
