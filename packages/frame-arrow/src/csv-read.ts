/**
 * Frame.fromCSV() — the reader counterpart to csv.ts's tableToCSV() writer.
 * @johnhenry/math-plus-frame-arrow had a CSV writer since v1 but no reader at all (an
 * asymmetry consumers hit directly -- see johnhenry/math-plus#86, filed
 * by graphculator after having to hand-roll its own app-side CSV parser
 * for exactly this gap).
 *
 * Two stages: `tokenizeCsv` (RFC-4180 tokenizing -- quoted fields, doubled-
 * quote escapes, commas/newlines inside quotes, CRLF or LF line endings)
 * and `readRecords` (which row holds the names, or the caller's own names;
 * ragged rows rejected with a clear error rather than silently padded,
 * since for a data-import flow a column-count mismatch almost always means
 * a quoting bug in the source) produces a plain header + string-rows shape,
 * then `parseCsvToTable` infers a per-column dtype and builds the Arrow
 * Table via vector-build.ts's `buildVector` (never `vectorFromArray`'s bare
 * type inference -- same sharp-edge-#4 rule every other column-construction
 * path in this package follows).
 */
import { Bool, Float64, Int64, type Table, Utf8, type Vector } from "apache-arrow";
import { firstRepeated, refuseRepeatedNames } from "./plan-names.ts";
import { buildVector, tableOf } from "./vector-build.ts";

export interface FromCsvOptions {
  /** The column names, one for every column of the file. They replace the ones in the header row, which is still skipped. */
  readonly header?: readonly string[];
  /** Pass false when the first row holds data and not names. `header` must then give the names. Default: true. */
  readonly hasHeader?: boolean;
}

/** The records of `text`, without the empty lines. */
function tokenizeCsv(text: string): string[][] {
  const records: string[][] = [];
  let field = "";
  let record: string[] = [];
  let inQuotes = false;
  // Excel and others put a byte order mark in front of a UTF-8 file. It says how the text is encoded and is not part of it.
  let i = text.startsWith("\ufeff") ? 1 : 0;

  const pushField = () => {
    record.push(field);
    field = "";
  };
  const pushRecord = () => {
    pushField();
    records.push(record);
    record = [];
  };

  while (i < text.length) {
    const ch = text[i]!;
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        i++;
        continue;
      }
      field += ch;
      i++;
      continue;
    }
    if (ch === '"' && field.length === 0) {
      // A quote only OPENS a quoted section at field start (RFC 4180 forbids
      // quotes in unquoted fields entirely; the lenient convention -- what
      // Python's csv module does -- is to treat a mid-field quote as a
      // literal character, which the `else` fallthrough below handles).
      inQuotes = true;
      i++;
      continue;
    }
    if (ch === ",") {
      pushField();
      i++;
      continue;
    }
    if (ch === "\r" && text[i + 1] === "\n") {
      pushRecord();
      i += 2;
      continue;
    }
    if (ch === "\n" || ch === "\r") {
      pushRecord();
      i++;
      continue;
    }
    field += ch;
    i++;
  }
  if (inQuotes) throw new Error("Unterminated quoted field.");
  // Final record, unless the text ended exactly on a record boundary.
  if (field.length > 0 || record.length > 0) pushRecord();

  // A trailing newline leaves no phantom empty record (handled above), but a
  // genuinely empty line mid-file parses as a single empty field -- drop those.
  return records.filter((r) => !(r.length === 1 && r[0] === ""));
}

/** Column names that are all different, as near to those of the file as possible, for the error that asks for them. */
function distinctNames(names: readonly string[]): string[] {
  const taken = new Set(names);
  const used = new Set<string>();
  return names.map((name, i) => {
    let out = name.trim() === "" ? `column_${i + 1}` : name;
    if (out !== name || used.has(name)) {
      const base = out;
      for (let n = 2; taken.has(out) || used.has(out); n++) out = `${base}_${n}`;
    }
    used.add(out);
    return out;
  });
}

const describe = (value: unknown): string => (value === null || value === undefined ? String(value) : `of type ${typeof value}`);

/** Names and rows of a CSV file. Every row has as many cells as there are names, and no name occurs twice. */
function readRecords(text: string, options: FromCsvOptions | null | undefined): { names: readonly string[]; rows: string[][] } {
  const { header, hasHeader = true } = options ?? {};
  if (header !== undefined && !Array.isArray(header)) {
    throw new TypeError('Frame.fromCSV: `header` must be an array of column names, such as ["a", "b"]. For a file without a header row, also pass hasHeader: false.');
  }
  const wrong = header ? Array.from(header as readonly unknown[]).findIndex((name) => typeof name !== "string") : -1;
  if (wrong !== -1) {
    throw new TypeError(`Frame.fromCSV: every name in \`header\` must be a string, but name ${wrong + 1} is ${describe(header?.[wrong])}.`);
  }
  const records = tokenizeCsv(text);
  if (hasHeader && records.length < 1) throw new Error("Need at least a header row.");
  const width = records[0]?.length ?? header?.length ?? 0;
  if (!hasHeader && !header) {
    const names = Array.from({ length: width }, (_, i) => `column_${i + 1}`);
    throw new Error(`Frame.fromCSV: hasHeader: false needs the column names too: Frame.fromCSV(text, { hasHeader: false, header: ${JSON.stringify(names)} }).`);
  }
  const names = header ?? records[0]!;
  const rows = hasHeader ? records.slice(1) : records;
  if (names.length !== width) {
    throw new Error(`Frame.fromCSV: \`header\` has ${names.length} names, but the ${hasHeader ? "header" : "first"} row of the file has ${width} fields. Name every column, and drop() the ones you do not need afterwards.`);
  }
  for (const [rowIndex, row] of rows.entries()) {
    if (row.length !== width) {
      throw new Error(`Row ${rowIndex + 1} has ${row.length} fields, but the ${hasHeader ? "header" : "first row"} has ${width}.`);
    }
  }
  if (header) refuseRepeatedNames("Frame.fromCSV", header, "Give every name in `header` once.");
  const repeated = firstRepeated(names);
  if (repeated !== undefined) {
    const distinct = distinctNames(names);
    const empty = distinct.filter((_, i) => names[i]!.trim() === "" && rows.every((row) => row[i]!.trim() === ""));
    const drop = empty.length > 0 ? `.drop(${empty.map((name) => JSON.stringify(name)).join(", ")})` : "";
    throw new Error(
      `Frame.fromCSV: more than one column is called "${repeated}". Pass names to use in place of the header row: ` +
        `Frame.fromCSV(text, { header: ${JSON.stringify(distinct)} })${drop}`,
    );
  }
  return { names, rows };
}

type InferredDType = "bool" | "int64" | "float64" | "utf8";

const INT_PATTERN = /^-?\d+$/;

/**
 * Classifies one column's non-empty cell strings into the narrowest dtype
 * they all agree on -- bool only if EVERY non-empty cell is exactly "true"/
 * "false" (case-insensitive), int64 only if every one matches a strict
 * integer pattern (parsed via `BigInt`, not `Number`, so large integers
 * outside `Number.MAX_SAFE_INTEGER` stay exact -- a real precision
 * advantage over the `Number()`-based inference graphculator's own
 * app-side parser used), float64 if every one parses as a finite JS
 * number (a mix of integer- and decimal-looking cells widens to float64,
 * the same int64-only-if-BOTH-operands-int64 promotion rule schema-infer.ts
 * uses for arithmetic), utf8 otherwise (including an all-empty column,
 * which carries no evidence either way).
 */
function inferColumnDType(cells: readonly string[]): InferredDType {
  let sawAny = false;
  let allBool = true;
  let allInt = true;
  let allFloat = true;
  for (const raw of cells) {
    const cell = raw.trim();
    if (cell === "") continue;
    sawAny = true;
    const lower = cell.toLowerCase();
    if (lower !== "true" && lower !== "false") allBool = false;
    if (!INT_PATTERN.test(cell)) allInt = false;
    if (!Number.isFinite(Number(cell))) allFloat = false;
  }
  if (!sawAny) return "utf8";
  if (allBool) return "bool";
  if (allInt) return "int64";
  if (allFloat) return "float64";
  return "utf8";
}

function cellToTypedValue(raw: string, dtype: InferredDType): bigint | number | boolean | string | null {
  const cell = raw.trim();
  if (cell === "") return null;
  switch (dtype) {
    case "bool":
      return cell.toLowerCase() === "true";
    case "int64":
      return BigInt(cell);
    case "float64":
      return Number(cell);
    case "utf8":
      return raw;
  }
}

function arrowTypeForInferred(dtype: InferredDType) {
  switch (dtype) {
    case "bool":
      return new Bool();
    case "int64":
      return new Int64();
    case "float64":
      return new Float64();
    case "utf8":
      return new Utf8();
  }
}

/** The table of a CSV text, with per-column dtype inferred from the CSV text itself. Used by `Frame.fromCSV`. */
export function parseCsvToTable(text: string, options?: FromCsvOptions | null): Table {
  const { names, rows } = readRecords(text, options);
  const cols = new Map<string, Vector>();
  names.forEach((name, columnIndex) => {
    const cells = rows.map((row) => row[columnIndex] ?? "");
    const dtype = inferColumnDType(cells);
    const values = cells.map((cell) => cellToTypedValue(cell, dtype));
    cols.set(name, buildVector(values, arrowTypeForInferred(dtype)));
  });
  return tableOf(cols, rows.length);
}
