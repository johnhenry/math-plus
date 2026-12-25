/** The `filter` option, made to treat null as SQL, pyarrow and the Frame's own `filter` do. */
import type { ParquetQueryFilter } from "hyparquet";

const ORDER = ["$gt", "$gte", "$lt", "$lte"];

/**
 * `filter` for hyparquet, with nulls as every other tool has them:
 *
 * - No order comparison matches null. hyparquet compares with JavaScript's operators, for which null counts as 0:
 *   `{ $gte: 0 }` would return the rows without a value (issue #216).
 * - A field of a null struct is null. hyparquet has `undefined` there, which its `$eq: null` does not match (issue #257).
 */
export function withoutNullMatches(filter: ParquetQueryFilter): ParquetQueryFilter {
  const [key, parts] = Object.entries(filter).find(([k, v]) => ["$and", "$or", "$nor"].includes(k) && Array.isArray(v)) ?? [];
  if (key) return { ...filter, [key]: parts.map(withoutNullMatches) };
  return and(Object.entries(filter).flatMap(([path, condition]) => conditionsOn(path, condition)));
}

const and = (filters: ParquetQueryFilter[]): ParquetQueryFilter => (filters.length === 1 ? (filters[0] as ParquetQueryFilter) : { $and: filters });

/** The filters that together say that `condition` holds for the column or field `path`. */
function conditionsOn(path: string, condition: unknown): ParquetQueryFilter[] {
  const on = (c: unknown) => ({ [path]: c }) as ParquetQueryFilter;
  const isNull = { $or: [on({ $eq: null }), on({ $eq: undefined })] };
  if (condition === null) return [isNull];
  if (typeof condition !== "object" || Array.isArray(condition)) return [on(condition)]; // a plain value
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
