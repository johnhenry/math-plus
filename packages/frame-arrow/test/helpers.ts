/**
 * Test-only Arrow construction helpers. Deliberately independent of
 * src/vector-build.ts (which is what's under test) — these mirror what a
 * real apache-arrow consumer would write, following docs/spikes/arrow-parity.md's
 * recipes (explicit types always; timestamps via makeData, never a Builder).
 */
import { execFileSync } from "node:child_process";
import {
  type DataType,
  DateDay,
  Field,
  makeData,
  Timestamp,
  Vector,
} from "apache-arrow";

/** Build a timestamp Vector from exact epoch values in the column's own unit (ms, us or ns). */
export function timestampVector(values: readonly (bigint | null)[], type: Timestamp): Vector {
  const n = values.length;
  const data = new BigInt64Array(n);
  const nullBitmap = new Uint8Array(Math.max(1, Math.ceil(n / 8)));
  let nullCount = 0;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v === null || v === undefined) {
      nullCount++;
    } else {
      data[i] = v;
      nullBitmap[i >> 3] |= 1 << (i & 7);
    }
  }
  return new Vector([makeData({ type, length: n, nullCount, nullBitmap, data })]);
}

/** Build a Data chunk with an explicit type, for constructing intentionally
 * "poisoned" columns (e.g. decimal128) used in pruning tests. */
export function field(name: string, type: DataType, nullable = true): Field {
  return new Field(name, type, nullable);
}

/** Build a date32 Vector from day counts (days since 1970-01-01), straight from the int32 buffer. */
export function dateVector(values: readonly (number | null)[]): Vector {
  const data = Int32Array.from(values, (v) => v ?? 0);
  const nullBitmap = new Uint8Array(Math.max(1, Math.ceil(values.length / 8)));
  values.forEach((v, i) => {
    if (v !== null) nullBitmap[i >> 3] |= 1 << (i & 7);
  });
  const nullCount = values.filter((v) => v === null).length;
  return new Vector([makeData({ type: new DateDay(), length: values.length, nullCount, nullBitmap, data })]);
}

function resolvePython(): string | undefined {
  for (const candidate of [process.env.MATH_PLUS_ORACLE_PYTHON, "python3"]) {
    if (!candidate) continue;
    try {
      execFileSync(candidate, ["-c", "import pyarrow"], { stdio: "ignore" });
      return candidate;
    } catch {
      // try next
    }
  }
  return undefined;
}

/** pyarrow oracle, resolved like every other oracle in this repo (docs/TESTING.md). */
export const PYTHON = resolvePython();
export const PYARROW_SKIP_REASON = "no python with pyarrow found (set MATH_PLUS_ORACLE_PYTHON)";

/** Run an inline python script; extra arguments arrive as `sys.argv[1:]`, stdout is parsed as JSON. */
export function runPyarrowJson(script: string, ...args: string[]): unknown {
  if (!PYTHON) throw new Error(PYARROW_SKIP_REASON);
  return JSON.parse(execFileSync(PYTHON, ["-c", script, ...args], { encoding: "utf8" }));
}
