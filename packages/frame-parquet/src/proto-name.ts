/** Columns and fields with a name that hyparquet cannot use: `__proto__` (issue #240), and in a filter one with a dot (issue #254). */
import type { FileMetaData, ParquetQueryFilter } from "hyparquet";

/** The names that stand for others while hyparquet reads. It collects the values in plain objects, which cannot hold
 * `__proto__`, and takes a dot in a filter for the way to a field. `inFilter` are the names that the filter uses, and
 * `taken` those in the file; no stand-in is one of them. */
export function standInsFor(taken: readonly string[], inFilter: readonly string[]): (name: string) => string {
  const used = new Set([...taken, ...inFilter]);
  const standIns = new Map<string, string>();
  for (const name of ["__proto__", ...inFilter.filter((n) => n.includes("."))]) {
    if (standIns.has(name)) continue;
    let standIn = name === "__proto__" ? "proto" : "dotted";
    while (used.has(standIn)) standIn += "_";
    used.add(standIn);
    standIns.set(name, standIn);
  }
  return (name) => standIns.get(name) ?? name;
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

/** `filter` with the keys that hyparquet needs; `paths` has the parts of each key. */
export function filterWithNames(filter: ParquetQueryFilter, paths: ReadonlyMap<string, string[]>, nameOf: (name: string) => string): ParquetQueryFilter {
  return Object.fromEntries(
    Object.entries(filter).map(([key, value]) => [
      paths.get(key)?.map(nameOf).join(".") ?? key,
      ["$and", "$or", "$nor"].includes(key) && Array.isArray(value) ? value.map((f) => filterWithNames(f, paths, nameOf)) : value,
    ]),
  ) as ParquetQueryFilter;
}
