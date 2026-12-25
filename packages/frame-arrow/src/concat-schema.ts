/** The schema of a `concat`, and the check that its frames have the same columns with the same types. */
import { DataType, type Field, Schema } from "apache-arrow";
import { describeField, type DType, dtypeLabel, isNestedType, isNumericDType, mapEntryFields } from "./dtype.ts";
import { withFlags } from "./nullable.ts";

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

/**
 * `fields[0]`, nullable when any of `fields` is, also for the fields inside a list, struct or map. The types are the same.
 * Arrow does not allow null for the entries of a map or their keys, so one frame that says so is enough (`strict`).
 */
function mergeNullable(fields: readonly Field[], strict = false): Field {
  const { type } = fields[0] as Field;
  const isMap = DataType.isMap(type);
  const isEntries = strict && DataType.isStruct(type);
  return withFlags(
    fields[0] as Field,
    strict ? fields.every((f) => f.nullable) : fields.some((f) => f.nullable),
    isNestedType(type) ? (type.children as Field[]).map((_, i) => mergeNullable(fields.map((f) => f.type.children[i] as Field), isMap || (isEntries && i === 0))) : [],
  );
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
