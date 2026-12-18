/**
 * How the 0.3.0 server is compared with `baseline.json`, which was captured from the pre-v2 server and still
 * describes the nine original tools exactly. Everything must match byte for byte EXCEPT the documented additive
 * changes listed here, each of which is explained in the changeset and the PR:
 *
 *  - `linalg_solve` success results gain a `residualNorm` field (the solution `x` is unchanged for the baseline call).
 *
 * Failure results of the baseline calls are unchanged (the ragged-matrix message predates 0.3.0 and is kept).
 */
import assert from "node:assert/strict";

export const BASELINE_ADDITIVE_FIELDS: Record<string, string[]> = { linalg_solve: ["residualNorm"] };

type Content = Array<{ type: string; text: string }>;

export function assertMatchesBaseline(name: string, actual: Content, expected: Content, isError: boolean, label = name): void {
  if (isError) return assert.deepEqual(actual, expected, label);
  const extra = BASELINE_ADDITIVE_FIELDS[name];
  const a = actual[0]?.text ?? "";
  const e = expected[0]?.text ?? "";
  if (extra === undefined || a === e) return assert.deepEqual(actual, expected, label);
  const parsed = JSON.parse(a) as Record<string, unknown>;
  for (const k of extra) assert.ok(k in parsed, `${label}: expected additive field ${k}`);
  for (const k of extra) delete parsed[k];
  assert.equal(JSON.stringify(parsed, null, 2), e, `${label}: everything except ${extra.join(", ")} is byte-identical`);
}
