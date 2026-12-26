/**
 * The `filter` option, made to treat null as SQL, pyarrow and the Frame's own `filter` do, but for a negation:
 * `$not` and `$nor` around a comparison return every row that it does not match, and so the nulls too.
 */
import type { ParquetQueryFilter, SchemaTree } from "hyparquet";
import { isListGroup, isMapGroup } from "./schema.ts";

const ORDER = ["$gt", "$gte", "$lt", "$lte"];
const OPERATORS = [...ORDER, "$eq", "$ne", "$in", "$nin", "$not"];

/**
 * `filter` for hyparquet, with nulls as other tools have them, but for `$not` and `$nor` (see above):
 *
 * - No order comparison matches null. hyparquet compares with JavaScript's operators, for which null counts as 0:
 *   `{ $gte: 0 }` would return the rows without a value (issue #216).
 * - A field of a null struct is null. hyparquet has `undefined` there, which its `$eq: null` does not match (issue #257).
 *
 * Every key holds. Of a filter with `$and`, `$or` or `$nor`, hyparquet uses one of these and no other key (issue #260).
 */
export function withoutNullMatches(filter: ParquetQueryFilter): ParquetQueryFilter {
  return and(
    Object.entries(filter).flatMap(([key, value]) =>
      ["$and", "$or", "$nor"].includes(key) && Array.isArray(value)
        ? [{ [key]: value.map(withoutNullMatches) } as unknown as ParquetQueryFilter]
        : conditionsOn(key, value),
    ),
  );
}

/**
 * The columns and struct fields that `filter` names, each with its parts: "s.a" is the field "a" of "s", or the column
 * "s.a". Throws for one that the file does not have; hyparquet would find null there (issues #254, #261).
 */
export function pathsOf(filter: ParquetQueryFilter, tree: SchemaTree): Map<string, string[]> {
  const keys = (f: ParquetQueryFilter): string[] =>
    Object.entries(f).flatMap(([key, value]) => (["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.flatMap(keys) : [key]));
  return new Map(keys(filter).map((key) => [key, pathOf(key, tree)]));
}

/** hyparquet compares a decimal rounded, and a map as an object that has lost the types and repeats of its keys. */
export const refusal = (column: string): Error =>
  new Error(`readParquet: \`filter\` cannot be used on column "${column}", which holds a map or a decimal; read it and filter the rows instead`);

function pathOf(key: string, tree: SchemaTree): string[] {
  const found = readings(key.split("."), tree);
  if (found.length > 1) {
    const meanings = found.map((path) => path.map((name) => JSON.stringify(name)).join(" > ")).join(" or ");
    throw new Error(`readParquet: \`filter\`: "${key}" can mean ${meanings} in this file; read the rows and filter them instead`);
  }
  if (found[0]) return found[0];
  const { node, path, rest } = lastFound(tree, key.split("."));
  if (isMapGroup(node)) throw refusal(path[0] as string);
  const names = node.children.map((c) => c.element.name).join(", ");
  if (node === tree) throw new Error(`readParquet: \`filter\`: no such column "${rest[0]}" (available: ${names})`);
  const isStruct = node.children.length > 0 && !isListGroup(node) && !isRepeated(node);
  throw new Error(`readParquet: \`filter\`: "${path.join(".")}" has no field "${rest.join(".")}" (${isStruct ? `available: ${names}` : "it is not a struct"})`);
}

/** What the longest known names at the start of `parts` lead to, and the parts that are missing there. */
function lastFound(node: SchemaTree, parts: string[], path: string[] = []): { node: SchemaTree; path: string[]; rest: string[] } {
  for (let n = parts.length; n > 0; n--) {
    const name = parts.slice(0, n).join(".");
    const child = childOf(node, name);
    if (child) return lastFound(child, parts.slice(n), [...path, name]);
  }
  return { node, path, rest: parts };
}

/** Every way to read `parts` as names from `node` on; a name can hold dots itself. */
function readings(parts: string[], node: SchemaTree): string[][] {
  if (parts.length === 0) return [[]];
  return parts.flatMap((_, i) => {
    const name = parts.slice(0, i + 1).join(".");
    const child = childOf(node, name);
    return child ? readings(parts.slice(i + 1), child).map((path) => [name, ...path]) : [];
  });
}

/** A column or field that is repeated without a LIST group: a cell is a list of what `node` describes. */
const isRepeated = (node: SchemaTree): boolean => node.path.length > 0 && node.element.repetition_type === "REPEATED";

/** The column or struct field `name`, or for a number the element of a list. */
function childOf(node: SchemaTree, name: string): SchemaTree | undefined {
  if (isMapGroup(node)) return undefined;
  if (isListGroup(node)) return /^\d+$/.test(name) ? node.children[0]?.children[0] : undefined;
  if (isRepeated(node)) return /^\d+$/.test(name) ? { ...node, element: { ...node.element, repetition_type: "REQUIRED" } } : undefined;
  return node.children.find((c) => c.element.name === name);
}

const and = (filters: ParquetQueryFilter[]): ParquetQueryFilter => (filters.length === 1 ? (filters[0] as ParquetQueryFilter) : { $and: filters });

/** The filters that together say that `condition` holds for the column or field `path`. */
function conditionsOn(path: string, condition: unknown): ParquetQueryFilter[] {
  const on = (c: unknown) => ({ [path]: c }) as ParquetQueryFilter;
  const isNull = { $or: [on({ $eq: null }), on({ $eq: undefined })] };
  if (condition === null) return [isNull];
  // A plain value. hyparquet matches it as it matches `$eq`, but skips row groups for operators only (issue #263).
  if (typeof condition !== "object") return [on({ $eq: condition })];
  if (Array.isArray(condition)) return [on(condition)]; // the empty list of a repeated column, which $eq does not match
  requireOperators(path, condition);
  const { $not, ...rest } = condition as Record<string, unknown>;
  const filters: ParquetQueryFilter[] = [];
  if ($not !== undefined) filters.push({ $nor: [and(conditionsOn(path, $not))] });
  if (rest.$eq === null) filters.push(isNull);
  if (rest.$ne === null) filters.push({ $nor: [isNull] });
  for (const op of ["$eq", "$ne"]) if (rest[op] === null) delete rest[op];
  for (const op of ["$in", "$nin"]) if (Array.isArray(rest[op]) && rest[op].includes(null)) rest[op] = [...rest[op], undefined];
  if (ORDER.some((op) => op in rest) && (rest.$nin === undefined || Array.isArray(rest.$nin))) rest.$nin = [...(rest.$nin ?? []), null];
  return Object.keys(rest).length > 0 || filters.length === 0 ? [...filters, on(rest)] : filters;
}

/** hyparquet takes every object for a set of operators, and one that it does not know matches every row (issue #267). */
function requireOperators(path: string, condition: object): void {
  const fail = (what: string) => {
    throw new Error(`readParquet: \`filter\`: the condition on "${path}" ${what}`);
  };
  const known = `(available: ${OPERATORS.join(", ")})`;
  const prototype = Object.getPrototypeOf(condition) as { constructor?: { name?: string } } | null;
  const isPlain = prototype === null || Object.getPrototypeOf(prototype) === null; // also an object of another realm
  if (condition instanceof Date) fail("is a Date; compare with the stored value, a bigint for a timestamp and a day count for a date");
  if (!isPlain) fail(`is a ${prototype?.constructor?.name ?? "value"}, which cannot be compared`);
  const unknown = Object.keys(condition).filter((key) => !OPERATORS.includes(key));
  if (unknown.length > 0) fail(`has an unknown operator ${unknown.map((key) => JSON.stringify(key)).join(", ")} ${known}`);
  if (Object.keys(condition).length === 0) fail(`has no operator ${known}`);
}
