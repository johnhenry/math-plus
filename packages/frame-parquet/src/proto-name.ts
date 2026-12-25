/** Columns and fields called `__proto__`, which hyparquet cannot read by that name (issue #240). */
import type { FileMetaData, ParquetQueryFilter } from "hyparquet";

/** The name that stands for a column or field called `__proto__` while hyparquet reads: it collects the values in plain
 * objects, which cannot hold that name. No column or field of the file has this name already. */
export function standInFor(metadata: FileMetaData): (name: string) => string {
  let standIn = "proto";
  while (metadata.schema.some((e) => e.name === standIn)) standIn += "_";
  return (name) => (name === "__proto__" ? standIn : name);
}

export function withNames(metadata: FileMetaData, nameOf: (name: string) => string): FileMetaData {
  if (!metadata.schema.some((e) => nameOf(e.name) !== e.name)) return metadata;
  return {
    ...metadata,
    schema: metadata.schema.map((e) => ({ ...e, name: nameOf(e.name) })),
    row_groups: metadata.row_groups.map((group) => ({
      ...group,
      columns: group.columns.map((c) => ({ ...c, meta_data: c.meta_data && { ...c.meta_data, path_in_schema: c.meta_data.path_in_schema.map(nameOf) } })),
    })),
  };
}

export function filterWithNames(filter: ParquetQueryFilter, nameOf: (name: string) => string): ParquetQueryFilter {
  return Object.fromEntries(
    Object.entries(filter).map(([key, value]) => [
      key.split(".").map(nameOf).join("."),
      ["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.map((f) => filterWithNames(f, nameOf)) : value,
    ]),
  ) as ParquetQueryFilter;
}
