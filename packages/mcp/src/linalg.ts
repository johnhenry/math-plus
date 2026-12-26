/**
 * Shared matrix checks for `linalg_solve` and `linalg_ops`: shape validation and the singularity test.
 *
 * The singularity rule (documented in the package README and the numeric skill): scale the matrix by an exact
 * power of two so its largest entry is in [0.7, 1.5), factor it with partial-pivoting LU, and call it singular
 * or too ill-conditioned when the smallest pivot |u_ii| is at or below {@link PIVOT_TOL} (1e-10). The scaling
 * makes the test relative to the matrix norm (a matrix of 1e-30s is judged like a matrix of 1s), and it is
 * exact in floating point, so well-posed systems produce bit-identical solutions to the unscaled solver. The
 * rule is stricter than the one of `MatrixMath.solve`, which from math 0.5.0 throws only when a pivot is no larger
 * than its own possible rounding error. With math 0.0.1 (Node 24) the solver instead writes 0 for a component whose
 * pivot is below an absolute 1e-12; the tolerance sits above that, so this never happens for an accepted system.
 * `linalg_solve` adds a backward-error check on top.
 *
 * Everything here calls `MatrixMath` from @johnhenry/math directly, in plain f64 arrays. The adapter-math `linalg`
 * wrappers round-trip through Tensors whose default dtype is f32, which would round every result to ~7 digits
 * (`solve([[3]], [1])` gives 0.3333333432674408) and fail the backward-error check below.
 */
import { MatrixMath } from "@johnhenry/math";

/** Smallest acceptable |pivot| relative to the largest entry of the matrix. Roughly: condition numbers above ~1e10 are refused. */
export const PIVOT_TOL = 1e-10;
/** Largest acceptable backward error ||Ax-b||_inf / (||A||_inf ||x||_inf + ||b||_inf) for `linalg_solve`. */
export const BACKWARD_ERROR_TOL = 1e-8;

export function singularError(detail: string): Error {
  return new Error(`a is singular or too ill-conditioned (${detail}); the system has no unique, numerically trustworthy solution`);
}

export function requireSquare(rows: number[][], what = "a"): number {
  const n = rows.length;
  const cols = rows[0]?.length ?? 0;
  if (cols !== n) throw new Error(`${what} must be square, got ${n} x ${cols}`);
  return n;
}

/** Exact power-of-two scale `s` with max|a_ij| / s in [0.7, 1.5). Throws the singular error for an all-zero matrix. */
export function powerOfTwoScale(rows: number[][]): number {
  let max = 0;
  for (const r of rows) for (const v of r) if (Math.abs(v) > max) max = Math.abs(v);
  if (max === 0) throw singularError("every entry is zero");
  const exp = Math.max(-1000, Math.min(1000, Math.round(Math.log2(max))));
  return 2 ** exp;
}

export function scaled(rows: number[][], s: number): number[][] {
  return rows.map((r) => r.map((v) => v / s));
}

const rowsOf = (m: Iterable<Iterable<number>>): number[][] => [...m].map((r) => [...r]);

/** Throws unless the (already scaled) square matrix passes the pivot test. */
export function assertNonsingular(scaledRows: number[][]): void {
  const U = rowsOf(MatrixMath.lu(scaledRows).U);
  let min = Infinity;
  for (let i = 0; i < scaledRows.length; i++) min = Math.min(min, Math.abs((U[i] as number[])[i] as number));
  if (!(min > PIVOT_TOL)) {
    throw singularError(`smallest pivot ${min.toExponential(2)} is not above ${PIVOT_TOL} times the largest entry`);
  }
}

export function matVec(a: number[][], x: number[]): number[] {
  return a.map((row) => row.reduce((s, v, j) => s + v * (x[j] as number), 0));
}

/** Solve A x = b with the checks above. Returns x and the 2-norm of the residual A x - b (in the units of b). */
export function checkedSolve(a: number[][], b: number[]): { x: number[]; residualNorm: number } {
  const s = powerOfTwoScale(a);
  const As = scaled(a, s);
  assertNonsingular(As);
  const x = [...MatrixMath.solve(As, b.map((v) => v / s))];
  const r = matVec(a, x).map((v, i) => v - (b[i] as number));
  const residualNorm = Math.sqrt(r.reduce((acc, v) => acc + v * v, 0));
  const normA = Math.max(...a.map((row) => row.reduce((acc, v) => acc + Math.abs(v), 0)));
  const normX = Math.max(...x.map(Math.abs));
  const normB = Math.max(...b.map(Math.abs));
  const rInf = Math.max(...r.map(Math.abs));
  if (!x.every(Number.isFinite) || !(rInf <= BACKWARD_ERROR_TOL * (normA * normX + normB))) {
    throw singularError(`the computed solution does not satisfy the system (backward error above ${BACKWARD_ERROR_TOL})`);
  }
  return { x, residualNorm };
}

/** Determinant of a square matrix, scaled to stay in range: det(A) = s^n det(A/s). */
export function determinant(a: number[][], s: number, As: number[][]): number {
  const { U, sign } = MatrixMath.lu(As);
  const u = rowsOf(U);
  let prod = sign;
  for (let i = 0; i < a.length; i++) prod *= (u[i] as number[])[i] as number;
  return prod * s ** a.length;
}

/** Inverse of a square matrix that passed {@link assertNonsingular}, via one solve per unit vector. */
export function inverse(As: number[][], s: number): number[][] {
  const n = As.length;
  const cols = Array.from({ length: n }, (_, j) => [...MatrixMath.solve(As, Array.from({ length: n }, (_, i) => (i === j ? 1 : 0)))]);
  return Array.from({ length: n }, (_, i) => cols.map((c) => (c[i] as number) / s));
}

/**
 * Numerical rank of the scaled matrix: the rows of its RREF with an entry above 1e-9, which the scaling makes relative.
 * Not `MatrixMath.rank`: from math 0.5.0 that counts singular values above about 1e-16 of the largest one, so
 * `[[1, 1], [1, 1 + 1e-13]]` has rank 2 there, while `inv` refuses the matrix.
 */
export function numericalRank(As: number[][]): number {
  return rowsOf(MatrixMath.rref(As)).filter((row) => row.some((v) => Math.abs(v) > 1e-9)).length;
}
