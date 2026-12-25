/** The schema of a `concat`, and the check that its frames have the same columns with the same types. */
import { type Data, DataType, Field, makeData, RecordBatch, Schema, Struct, Table } from "apache-arrow";
import { describeField, type DType, dtypeLabel, isNumericDType, mapEntryFields } from "./dtype.ts";

/** What tells apart two Arrow types of the same kind, apart from their children. */
const PARAMETERS = ["isSigned", "bitWidth", "precision", "scale", "unit", "timezone", "byteWidth", "listSize", "mode"] as const;

/**
 * True when the buffers of `a` can be read as `b`. Arrow's own `compareTypes` is not used: it ignores a decimal's
 * precision and scale, compares the ids of dictionaries, and takes an int32 read from IPC for another type than `Int32`.
 * The names of a list's item and a map's entries vary between writers and are ignored; those of a struct count.
 */
function sameType(a: DataType, b: DataType): boolean {
  if (a.typeId !== b.typeId) return false;
  if (DataType.isDictionary(a) && DataType.isDictionary(b)) return sameType(a.indices, b.indices) && sameType(a.dictionary, b.dictionary);
  const [p, q] = [a, b] as unknown as [Record<string, unknown>, Record<string, unknown>];
  if (PARAMETERS.some((key) => (p[key] ?? null) !== (q[key] ?? null))) return false;
  const [c, d] = [a, b].map((t) => (DataType.isMap(t) ? mapEntryFields(t) : (t.children ?? []))) as [Field[], Field[]];
  return c.length === d.length && c.every((f, i) => sameType(f.type, (d[i] as Field).type) && (!DataType.isStruct(a) || f.name === d[i]?.name));
}

/** The labels of two different types, in Arrow's own words when the short ones are equal or do not exist. */
function labels(a: Field, b: Field): [string, string] {
  try {
    const short = [a, b].map((f) => dtypeLabel(describeField(f))) as [string, string];
    if (short[0] !== short[1]) return short;
  } catch {
    // a type that Frame does not support
  }
  return [a.type.toString(), b.type.toString()];
}

const isInteger = (d: DType): boolean => d === "bool" || (isNumericDType(d) && !d.startsWith("float"));

/** How to give the column one type. Arrow's `setChild` is not an option: it leaves the old type in the schema. */
function advice(name: string, a: Field, b: Field): string {
  let target: DType | undefined;
  try {
    const dtypes = [a, b].map((f) => describeField(f).dtype);
    if (dtypes.every(isInteger)) target = "int64";
    else if (dtypes.every((d) => d === "bool" || isNumericDType(d))) target = "float64";
    else if (dtypes.every((d) => d === "utf8" || d === "dictionary")) target = "utf8";
  } catch {
    // a type that Frame does not support
  }
  const column = JSON.stringify(name);
  return target
    ? `Convert it where it is not ${target}: Frame.fromArrow(frame.toArrow().assign(new Table({ ${column}: frame.getSeries(${column}).cast("${target}").toVector() }))), with Table from "apache-arrow".`
    : `cast() does not convert between these types: build the column again with one type, from frame.getSeries(${column}).toArray(), or leave it out with drop(${column}).`;
}

const hasFields = (type: DataType): boolean => DataType.isList(type) || DataType.isStruct(type) || DataType.isMap(type);

/** `fields[0]`, nullable when any of `fields` is, also for the fields inside a list, struct or map. The types are the same. */
function mergeNullable(fields: readonly Field[]): Field {
  const first = fields[0] as Field;
  const nullable = fields.some((f) => f.nullable);
  const inner = hasFields(first.type) ? (first.type.children as Field[]) : [];
  const children = inner.map((_, i) => mergeNullable(fields.map((f) => f.type.children[i] as Field)));
  const sameChildren = children.every((f, i) => f === inner[i]);
  if (sameChildren && nullable === first.nullable) return first;
  const type = sameChildren ? first.type : (Object.assign(Object.create(Object.getPrototypeOf(first.type) as object), first.type, { children }) as DataType);
  return new Field(first.name, type, nullable, first.metadata);
}

/** `data` with `type`, which differs only in what is nullable. A dictionary keeps its own type, with its own id. */
function withType(data: Data, type: DataType): Data {
  if (!hasFields(type)) return data;
  const children = data.children.map((child, i) => withType(child, (type.children[i] as Field).type));
  return data.clone(type, data.offset, data.length, data.nullCount, data as never, children);
}

/** `table` with `schema`, from {@link concatSchema}. The type of a column is also stored in each batch. */
export function withSchema(table: Table, schema: Schema): Table {
  if (table.schema === schema) return table;
  if (table.numRows === 0) return new Table(schema);
  const batches = table.batches.map((batch) => {
    const children = batch.data.children.map((child, i) => withType(child as Data, (schema.fields[i] as Field).type));
    return new RecordBatch(schema, makeData({ type: new Struct(schema.fields), length: batch.numRows, nullCount: 0, children } as never) as never);
  });
  return new Table(schema, batches);
}

/**
 * The first schema, when all have the same column names, in any order, with the same types. Throws otherwise. A column that
 * is nullable in one of them is nullable in the result (issue #237).
 */
export function concatSchema(schemas: readonly Schema[]): Schema {
  const [first, ...rest] = schemas as [Schema, ...Schema[]];
  const a = first.names as string[];
  rest.forEach((schema, k) => {
    const b = schema.names as string[];
    if (a.length !== b.length || a.some((n) => !b.includes(n)) || b.some((n) => !a.includes(n))) {
      throw new Error(
        `Frame.concat: schema mismatch — frame 0 has columns [${a.join(", ")}], frame ${k + 1} has [${b.join(", ")}]. ` +
          `Use rename(), select() or withColumns() to give every frame the same columns.`,
      );
    }
    const pairs = (first.fields as Field[]).map((f) => [f, (schema.fields as Field[]).find((g) => g.name === f.name) as Field] as const);
    const different = pairs.filter(([f, g]) => !sameType(f.type, g.type));
    if (different.length === 0) return;
    const list = different.map(([f, g]) => {
      const [x, y] = labels(f, g);
      return `column "${f.name}" is ${x} in frame 0 and ${y} in frame ${k + 1}`;
    });
    const [f, g] = different[0] as (typeof different)[number];
    throw new TypeError(`Frame.concat: schema mismatch — ${list.join("; ")}. ${different.length > 1 ? "Start with the first. " : ""}${advice(f.name, f, g)}`);
  });
  const fields = (first.fields as Field[]).map((f) =>
    mergeNullable(schemas.map((schema) => (schema.fields as Field[]).find((g) => g.name === f.name) as Field)),
  );
  return fields.every((f, i) => f === first.fields[i]) ? first : new Schema(fields, first.metadata);
}
