import type { RowGroup } from "hyparquet";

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
