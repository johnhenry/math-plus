import type { FileMetaData, RowGroup } from "hyparquet";

/**
 * The row groups of a file, without the minimum and maximum of columns read as text when a filter cannot trust them:
 *
 * - hyparquet-writer before 0.17 cut them at 16 bytes, also inside a character, so that a filter skipped row groups that
 *   hold the value (issue #255). Those versions and later ones both name themselves "hyparquet"; files written here
 *   have another name.
 * - Writers may cut those of a binary column anywhere, and we read such a column as text (issue #256).
 */
export function withoutCutText({ schema, row_groups, created_by }: FileMetaData): RowGroup[] {
  const leaves = schema.filter((e) => e.type !== undefined); // in the order of a row group's columns
  const isMarked = leaves.map((e) => e.converted_type === "UTF8" || e.logical_type?.type === "STRING");
  if (created_by !== "hyparquet" && leaves.every((e, i) => e.type !== "BYTE_ARRAY" || isMarked[i])) return row_groups;
  return row_groups.map((group) => ({
    ...group,
    columns: group.columns.map((c, i) => {
      if (c.meta_data?.type !== "BYTE_ARRAY" || (isMarked[i] && created_by !== "hyparquet")) return c;
      const statistics = { null_count: c.meta_data.statistics?.null_count };
      return { ...c, column_index_offset: undefined, column_index_length: undefined, meta_data: { ...c.meta_data, statistics } };
    }),
  }));
}
