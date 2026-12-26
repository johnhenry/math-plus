import type { FileMetaData, RowGroup } from "hyparquet";

/**
 * The row groups of a file, without the minimum and maximum of columns for which a filter cannot use them:
 *
 * - hyparquet-writer before 0.17 cut them at 16 bytes, also inside a character, so that a filter skipped row groups that
 *   hold the value (issue #255). Those versions and later ones both name themselves "hyparquet"; files written here
 *   have another name.
 * - Writers may cut those of a binary column anywhere, and we read such a column as text (issue #256).
 * - Those of a repeated column are of its elements, but hyparquet compares them with a whole cell, a list (issue #278).
 *   It does not look at those of a list in a LIST group.
 */
export function withoutWrongBounds({ schema, row_groups, created_by }: FileMetaData): RowGroup[] {
  const leaves = schema.filter((e) => e.type !== undefined); // in the order of a row group's columns
  const isMarked = leaves.map((e) => e.converted_type === "UTF8" || e.logical_type?.type === "STRING");
  const isRight = leaves.map((e, i) => e.repetition_type !== "REPEATED" && (e.type !== "BYTE_ARRAY" || (isMarked[i] && created_by !== "hyparquet")));
  if (isRight.every(Boolean)) return row_groups;
  return row_groups.map((group) => ({
    ...group,
    columns: group.columns.map((c, i) => {
      if (!c.meta_data || isRight[i]) return c;
      const statistics = { null_count: c.meta_data.statistics?.null_count };
      return { ...c, column_index_offset: undefined, column_index_length: undefined, meta_data: { ...c.meta_data, statistics } };
    }),
  }));
}
