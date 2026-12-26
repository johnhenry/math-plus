/** Which columns of a GeoParquet file hold geometries. */
import type { FileMetaData, SchemaElement, SchemaTree } from "hyparquet";

/** Columns that may hold geometries: the file has "geo" metadata, but it cannot be read. */
const undecided = new WeakSet<SchemaElement>();

export const mayBeGeometry = (element: SchemaElement): boolean => undecided.has(element);

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

/**
 * Marks the geometry columns of a GeoParquet file with the logical type GEOMETRY or GEOGRAPHY, so that reading one is
 * refused. In the schema such a column is plain binary, which is read as text; only the "geo" entry of the file's
 * key-value metadata, a JSON text, tells the two apart. Only these columns depend on that entry, so nothing in it makes
 * this throw. A column that the schema gives a type, such as text, is never one. When the entry is not JSON at all,
 * every binary column without a type of its own is marked.
 */
export function markGeometry(tree: SchemaTree, metadata: FileMetaData): void {
  const text = metadata.key_value_metadata?.find(({ key }) => key === "geo")?.value;
  if (!text) return;
  let geo: unknown;
  let readable = true;
  try {
    geo = JSON.parse(text);
  } catch {
    readable = false;
  }
  const columns = isObject(geo) && isObject(geo.columns) ? geo.columns : {};
  for (const { element, children } of tree.children) {
    if (children.length > 0 || element.type !== "BYTE_ARRAY" || element.logical_type || element.converted_type) continue;
    if (!readable) {
      undecided.add(element);
      element.logical_type = { type: "GEOMETRY" };
    } else if (Object.hasOwn(columns, element.name)) {
      const column = columns[element.name];
      // Other encodings are not binary. An entry that is no object says nothing about the column but that it is one of these.
      if (isObject(column) && column.encoding !== "WKB") continue;
      element.logical_type = { type: isObject(column) && column.edges === "spherical" ? "GEOGRAPHY" : "GEOMETRY" };
    }
  }
}
