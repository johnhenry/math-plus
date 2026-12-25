/**
 * The `filter` option, made to leave out null in a comparison by order, as SQL, pyarrow and the Frame's own `filter` do.
 * A negated one differs from them: `$not` and `$nor` return every row that does not match, and so the nulls too.
 */
import type { ParquetQueryFilter } from "hyparquet";

const ORDER = ["$gt", "$gte", "$lt", "$lte"];

/**
 * `filter` with "is not null" added wherever a value is compared by order. hyparquet compares with JavaScript's
 * operators, for which null counts as 0: `{ $gte: 0 }` would return the rows without a value (issue #216).
 */
export function withoutNullMatches(filter: ParquetQueryFilter): ParquetQueryFilter {
  return Object.fromEntries(
    Object.entries(filter).map(([key, value]) => {
      if (["$and", "$or", "$nor"].includes(key) && Array.isArray(value)) return [key, value.map(withoutNullMatches)];
      return [key, conditionWithoutNull(value)];
    }),
  ) as ParquetQueryFilter;
}

/** The columns and struct fields that `filter` names, each as its parts: "s.a" is ["s", "a"]. */
export function pathsOf(filter: ParquetQueryFilter): string[][] {
  return Object.entries(filter).flatMap(([key, value]) =>
    ["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.flatMap(pathsOf) : [key.split(".")],
  );
}

function conditionWithoutNull(condition: unknown): unknown {
  if (typeof condition !== "object" || condition === null || Array.isArray(condition)) return condition; // a plain value
  const { $not, $nin, ...rest } = condition as Record<string, unknown>;
  const excluded = [...(Array.isArray($nin) ? $nin : []), ...(ORDER.some((op) => op in rest) ? [null] : [])];
  return {
    ...rest,
    ...($not === undefined ? {} : { $not: conditionWithoutNull($not) }),
    ...($nin !== undefined && !Array.isArray($nin) ? { $nin } : excluded.length > 0 || $nin ? { $nin: excluded } : {}),
  };
}
