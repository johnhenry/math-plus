/** The `filter` option, made to treat null as SQL, pyarrow and the Frame's own `filter` do, and to find all text. */
import type { ParquetQueryFilter, RowGroup } from "hyparquet";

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

/**
 * The row groups of a file, without the minimum and maximum of text columns when they can be wrong. hyparquet-writer
 * before 0.17 cut them at 16 bytes, also inside a character, so that a filter skipped row groups that hold the value
 * (issue #255). Those versions and later ones both name themselves "hyparquet"; files written here have another name.
 */
export function withoutCutText(rowGroups: RowGroup[], createdBy: string | undefined): RowGroup[] {
  if (createdBy !== "hyparquet") return rowGroups;
  return rowGroups.map((group) => ({
    ...group,
    columns: group.columns.map((c) => {
      if (c.meta_data?.type !== "BYTE_ARRAY") return c;
      const statistics = { null_count: c.meta_data.statistics?.null_count };
      return { ...c, column_index_offset: undefined, column_index_length: undefined, meta_data: { ...c.meta_data, statistics } };
    }),
  }));
}
