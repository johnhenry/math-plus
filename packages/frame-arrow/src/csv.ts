/**
 * Frame.toCSV(). Not part of Arrow's own IPC machinery — a small
 * hand-rolled writer, since apache-arrow doesn't ship one.
 *
 * bigint-safe (int64 renders as a decimal string, never reaches
 * JSON.stringify raw — see safe-json.ts) and renders timestamp cells as
 * exact ISO-8601 strings (reading the raw int64 buffer via access.ts, not
 * apache-arrow's lossy-for-microseconds Vector.get()). date32 cells render as
 * `YYYY-MM-DD`.
 */
import type { Field, Table, Vector } from "apache-arrow";
import { columnToArray } from "./access.ts";
import { describeField, isTimestampDType, type DType } from "./dtype.ts";
import { bigintSafeReplacer } from "./safe-json.ts";

function escapeCsvField(raw: string): string {
  if (/[",\n\r]/.test(raw)) return `"${raw.replace(/"/g, '""')}"`;
  return raw;
}

function timestampToISO(epoch: bigint, dtype: DType): string {
  if (dtype === "timestamp_ms") return new Date(Number(epoch)).toISOString();
  const [perMs, digits] = dtype === "timestamp_us" ? [1000n, 3] : [1_000_000n, 6];
  let msPart = epoch / perMs;
  let rem = epoch % perMs;
  if (rem < 0n) {
    rem += perMs;
    msPart -= 1n;
  }
  const base = new Date(Number(msPart)).toISOString(); // "....SSSZ"
  return base.slice(0, -1) + rem.toString().padStart(digits, "0") + "Z";
}

/** Days since 1970-01-01 as an ISO-8601 calendar date. Computed on the proleptic Gregorian calendar rather than with
 * `Date`, which cannot represent the whole int32 day range. */
function dateToISO(days: number): string {
  const z = days + 719_468; // days since 0000-03-01
  const era = Math.floor(z / 146_097); // one era is 400 years
  const dayOfEra = z - era * 146_097;
  const yearOfEra = Math.floor(
    (dayOfEra - Math.floor(dayOfEra / 1460) + Math.floor(dayOfEra / 36_524) - Math.floor(dayOfEra / 146_096)) / 365,
  );
  const dayOfYear = dayOfEra - (365 * yearOfEra + Math.floor(yearOfEra / 4) - Math.floor(yearOfEra / 100)); // from 1 March
  const mp = Math.floor((5 * dayOfYear + 2) / 153); // 0 = March
  const day = dayOfYear - Math.floor((153 * mp + 2) / 5) + 1;
  const month = mp < 10 ? mp + 3 : mp - 9;
  const year = yearOfEra + era * 400 + (month <= 2 ? 1 : 0);
  const yyyy =
    year >= 0 && year <= 9999 ? String(year).padStart(4, "0") : (year < 0 ? "-" : "+") + String(Math.abs(year)).padStart(6, "0");
  return `${yyyy}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function formatCell(value: unknown, dtype: DType): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "bigint") {
    if (isTimestampDType(dtype)) return timestampToISO(value, dtype);
    return value.toString();
  }
  if (dtype === "date32") return dateToISO(value as number);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "object") return JSON.stringify(value, bigintSafeReplacer);
  return String(value);
}

export function tableToCSV(table: Table): string {
  const fields = table.schema.fields as Field[];
  const columns = fields.map((f) => {
    const desc = describeField(f);
    return { dtype: desc.dtype, values: columnToArray(table.getChild(f.name) as Vector, desc.dtype) };
  });
  const header = fields.map((f) => escapeCsvField(f.name)).join(",");
  // A mark at the very start of a file counts as an encoding mark, not as text. In quotes it stays part of the name.
  const [first] = fields;
  const lines: string[] = [header.startsWith("\ufeff") && first ? `"${first.name}"${header.slice(first.name.length)}` : header];
  for (let i = 0; i < table.numRows; i++) {
    lines.push(columns.map((c) => escapeCsvField(formatCell(c.values[i], c.dtype))).join(","));
  }
  return lines.join("\n") + "\n";
}
