/**
 * The `filter` option, made to treat null as SQL, pyarrow and the Frame's own `filter` do, but for a negation:
 * `$not` and `$nor` around a comparison return every row that it does not match, and so the nulls too.
 */
import type { ParquetQueryFilter } from "hyparquet";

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

/** The columns and struct fields that `filter` names, each as its parts: "s.a" is ["s", "a"]. */
export function pathsOf(filter: ParquetQueryFilter): string[][] {
  return Object.entries(filter).flatMap(([key, value]) =>
    ["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.flatMap(pathsOf) : [key.split(".")],
  );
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
