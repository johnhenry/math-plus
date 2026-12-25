/**
 * Which columns, and which fields inside a list, struct or map, are nullable. The plan decides (`planArrowSchema`), so that
 * `.schema`, `toArrow()` and `toIPC()` agree (issue #237). The vectors that execute.ts builds cannot tell: Arrow calls one
 * without nulls nullable too.
 */
import { type Data, type DataType, Field, makeData, RecordBatch, Schema, Struct, Table } from "apache-arrow";
import { isNestedType } from "./dtype.ts";
import { buildVector } from "./vector-build.ts";

/** `field` with another `nullable` and other fields inside its type; the same object when nothing changes. */
export function withFlags(field: Field, nullable: boolean, children: readonly Field[]): Field {
  const sameChildren = children.every((f, i) => f === field.type.children[i]);
  if (sameChildren && nullable === field.nullable) return field;
  const type = sameChildren ? field.type : (Object.assign(Object.create(Object.getPrototypeOf(field.type) as object), field.type, { children }) as DataType);
  return new Field(field.name, type, nullable, field.metadata);
}

/** `field` with the flags of `planned`. Its own type stays: a lazy source may return another one than it announced. */
function flagged(field: Field, planned: Field | undefined, hasNulls = false): Field {
  if (!planned) return field;
  const inner = isNestedType(field.type) && field.type.typeId === planned.type.typeId ? (field.type.children as Field[]) : [];
  return withFlags(field, planned.nullable || hasNulls, inner.map((f, i) => flagged(f, planned.type.children[i] as Field | undefined)));
}

/** `data` with `type`, which differs only in what is nullable. A dictionary keeps its own type, with its own id. */
function withType(data: Data, type: DataType): Data {
  if (!isNestedType(type)) return data;
  const children = data.children.map((child, i) => withType(child, (type.children[i] as Field).type));
  return data.clone(type, data.offset, data.length, data.nullCount, data as never, children);
}

/** `table` with the nullability of `planned`. A column that has nulls stays nullable, also when its source denies it. */
export function withNullability(table: Table, planned: Schema): Table {
  const old = table.schema.fields as Field[];
  const byName = new Map((planned.fields as Field[]).map((f) => [f.name, f]));
  const fields = old.map((f, i) => flagged(f, byName.get(f.name), (table.getChildAt(i)?.nullCount ?? 0) > 0));
  if (fields.every((f, i) => f === old[i])) return table;
  const schema = new Schema(fields, table.schema.metadata);
  const batch = (children: Data[], length: number) =>
    new RecordBatch(schema, makeData({ type: new Struct(fields), length, nullCount: 0, children } as never) as never);
  // the type of a column is also stored in each batch
  if (table.numRows === 0) return new Table(schema, [batch(fields.map((f) => buildVector([], f.type).data[0] as Data), 0)]);
  return new Table(schema, table.batches.map((b) => batch(b.data.children.map((c, i) => withType(c as Data, (fields[i] as Field).type)), b.numRows)));
}
