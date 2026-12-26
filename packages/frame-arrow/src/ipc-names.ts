/**
 * Arrow JS writes a field whose name is empty as one without a name, and reads that as the name "null" (issue #242).
 * `toIPC` keeps the empty name.
 */
import { type DataType, Field, RecordBatch, Schema, Table } from "apache-arrow";

/** The writer asks `if (field.name)`. An empty String object passes that, and is written as the empty text. */
const EMPTY = new String("") as string;

const hasEmptyName = (field: Field): boolean => field.name === "" || ((field.type.children ?? []) as Field[]).some(hasEmptyName);

function named(field: Field): Field {
  if (!hasEmptyName(field)) return field;
  const children = ((field.type.children ?? []) as Field[]).map(named);
  const type = children.length === 0 ? field.type : (Object.assign(Object.create(Object.getPrototypeOf(field.type) as object), field.type, { children }) as DataType);
  return new Field(field.name === "" ? EMPTY : field.name, type, field.nullable, field.metadata);
}

/** `table` for Arrow's IPC writer only: the empty names in its schema are String objects. The same table without such names. */
export function withWritableNames(table: Table): Table {
  const fields = table.schema.fields as Field[];
  if (!fields.some(hasEmptyName)) return table;
  const schema = new Schema(fields.map(named), table.schema.metadata);
  // Arrow compares names with ===, which no two String objects pass, so every batch gets the schema object itself. The
  // constructor of RecordBatch would copy it.
  const batches = table.batches.map((b) => Object.assign(Object.create(RecordBatch.prototype) as RecordBatch, b, { schema }));
  return new Table(schema, batches);
}
