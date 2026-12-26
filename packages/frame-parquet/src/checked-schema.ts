/** What guards hyparquet against damaged files: a check of the footer. */
import { type FileMetaData, parquetSchema, type SchemaTree } from "hyparquet";
import { markGeometry } from "./geometry.ts";

/**
 * The schema tree of `metadata`, after checking the column chunks of every row group against it and against the size of
 * the file. hyparquet starts reading the first columns before it looks at the later ones, and stops at a wrong path or
 * offset, or never looks at a second copy of a column. Then nothing handles the errors of the reads that it started: an
 * unhandled rejection, which ends a Node process.
 *
 * It also marks the geometry columns, in the tree and in `metadata`: read that with `geoparquet: false`.
 */
export function checkedSchema(metadata: FileMetaData, byteLength: number): SchemaTree {
  const tree = parquetSchema(metadata);
  markGeometry(tree, metadata);
  const leaves = new Map<string, SchemaTree[]>();
  const visit = (node: SchemaTree): void => {
    const key = JSON.stringify(node.path);
    if (node.children.length === 0) leaves.set(key, [...(leaves.get(key) ?? []), node]);
    else node.children.forEach(visit);
  };
  visit(tree);
  metadata.row_groups.forEach((group, i) => {
    const refuse = (what: string): never => {
      throw new Error(`damaged Parquet file: row group ${i} ${what}`);
    };
    const seen = new Map<string, number>();
    for (const { meta_data: chunk, file_path } of group.columns) {
      if (!chunk) return refuse("has a column without metadata");
      const name = `"${chunk.path_in_schema.join(".")}"`;
      const key = JSON.stringify(chunk.path_in_schema);
      const nodes = leaves.get(key);
      if (!nodes) return refuse(`has a column ${name}, which is not in the schema`);
      const copies = (seen.get(key) ?? 0) + 1;
      seen.set(key, copies);
      if (copies > nodes.length) return refuse(`has the column ${name} more than once`);
      if (file_path) continue; // the offsets are those of another file; hyparquet refuses such a column before it reads
      const start = Number(chunk.dictionary_page_offset || chunk.data_page_offset);
      const size = Number(chunk.total_compressed_size);
      if (!(start >= 0 && size >= 0 && start + size <= byteLength)) return refuse(`has the column ${name} outside the file`);
      const flat = chunk.path_in_schema.length === 1 && nodes.every((node) => node.element.repetition_type !== "REPEATED");
      if (flat && chunk.num_values !== group.num_rows) return refuse(`has another number of values in the column ${name} than it has rows`);
    }
  });
  return tree;
}
