/**
 * Text that starts with a byte order mark (U+FEFF). Arrow JS decodes with a `TextDecoder` that drops the mark, and has no
 * option for it (issue #270). The stored bytes are right, so a column that has the mark somewhere is decoded here, and
 * every other column is left to Arrow.
 */
import { type Data, DataType, type Field, type Vector } from "apache-arrow";

const decoder = new TextDecoder("utf-8", { ignoreBOM: true }); // "ignore" means: treat it as text

/** The types whose cells are text. A Frame takes no others, such as LargeUtf8. */
export const isTextType = (type: DataType): boolean => DataType.isUtf8(type) || DataType.isDictionary(type);

const holdsText = (type: DataType): boolean => isTextType(type) || ((type.children ?? []) as Field[]).some((f) => holdsText(f.type));

/** Whether a text in `vector`, at any level, starts with a byte order mark. Only looks at the first bytes of each text. */
export function hasMarks(vector: Vector): boolean {
  if (!holdsText(vector.type)) return false;
  const seen = new Set<Vector>(); // chunks often share a dictionary
  for (const chunk of vector.data) if (chunkHasMarks(chunk, 0, chunk.length, seen)) return true;
  return false;
}

/** The same for the cells `from` to `to` of one chunk. A chunk can be a small part of a large buffer. */
function chunkHasMarks(chunk: Data | undefined, from: number, to: number, seen: Set<Vector>): boolean {
  if (!chunk || from >= to) return false;
  const { type, valueOffsets: offsets } = chunk;
  if (DataType.isUtf8(type)) {
    const bytes = chunk.values as Uint8Array;
    for (let i = from; i < to; i++) {
      const start = offsets[i] as number;
      if (bytes[start] === 0xef && bytes[start + 1] === 0xbb && bytes[start + 2] === 0xbf) return true;
    }
    return false;
  }
  if (DataType.isDictionary(type)) {
    const { dictionary } = chunk;
    if (!dictionary || seen.has(dictionary)) return false;
    seen.add(dictionary);
    return hasMarks(dictionary);
  }
  if (!holdsText(type)) return false;
  if (DataType.isStruct(type)) return chunk.children.some((child) => chunkHasMarks(child, from, to, seen));
  return chunkHasMarks(chunk.children[0], offsets[from] as number, offsets[to] as number, seen); // a list or map
}

/** The first row of each chunk, for vectors with several. */
const starts = new WeakMap<Vector, number[]>();

function chunkOf(vector: Vector, index: number): [Data, number] {
  if (vector.data.length === 1) return [vector.data[0] as Data, index];
  let firsts = starts.get(vector);
  if (!firsts) {
    let row = 0;
    firsts = vector.data.map((chunk) => (row += chunk.length) - chunk.length);
    starts.set(vector, firsts);
  }
  let [low, high] = [0, firsts.length - 1]; // the last chunk that starts at or before `index`
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if ((firsts[middle] as number) <= index) low = middle;
    else high = middle - 1;
  }
  return [vector.data[low] as Data, index - (firsts[low] as number)];
}

/** The text of a cell with all of its bytes, or null. `vector` is of a type that satisfies {@link isTextType}. */
export function textAt(vector: Vector, index: number): string | null {
  if (index < 0 || index >= vector.length || !vector.isValid(index)) return null;
  const [chunk, i] = chunkOf(vector, index);
  if (DataType.isDictionary(chunk.type)) return chunk.dictionary ? textAt(chunk.dictionary, Number(chunk.values[i])) : null;
  return decoder.decode((chunk.values as Uint8Array).subarray(chunk.valueOffsets[i], chunk.valueOffsets[i + 1]));
}
