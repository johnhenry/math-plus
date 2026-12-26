import assert from "node:assert/strict";
import { makeTest } from "../../../test/harness.ts";
// @ts-ignore -- bun types are not installed; only evaluated under Bun (see test/harness.ts)
const { test } = makeTest((globalThis as { Bun?: unknown }).Bun ? await import("bun:test") : null);
import { Frame } from "../src/index.ts";

test("Frame.fromCSV: infers int64 for an all-integer-looking column, hand-computed", () => {
  const frame = Frame.fromCSV("id,name\n1,alpha\n2,beta\n-3,gamma\n");
  assert.deepEqual(frame.columns, ["id", "name"]);
  assert.equal(frame.schema[0]?.dtype, "int64");
  assert.equal(frame.schema[1]?.dtype, "utf8");
  const rows = frame.toRows();
  assert.equal(rows.length, 3);
  assert.equal(rows[0]?.id, 1n);
  assert.equal(rows[2]?.id, -3n);
  assert.equal(rows[1]?.name, "beta");
});

test("Frame.fromCSV: a column mixing integer- and decimal-looking cells widens to float64", () => {
  const frame = Frame.fromCSV("value\n1\n2.5\n-3\n");
  assert.equal(frame.schema[0]?.dtype, "float64");
  const rows = frame.toRows();
  assert.equal(rows[0]?.value, 1);
  assert.equal(rows[1]?.value, 2.5);
});

test("Frame.fromCSV: infers bool only when every non-empty cell is exactly true/false (case-insensitive)", () => {
  const frame = Frame.fromCSV("active\nTrue\nfalse\nTRUE\n");
  assert.equal(frame.schema[0]?.dtype, "bool");
  const rows = frame.toRows();
  assert.deepEqual(rows.map((r) => r.active), [true, false, true]);
});

test("Frame.fromCSV: a column with a single non-bool/non-numeric cell falls back to utf8, not silently coerced", () => {
  const frame = Frame.fromCSV("mixed\n1\n2\nnotanumber\n");
  assert.equal(frame.schema[0]?.dtype, "utf8");
  assert.deepEqual(
    frame.toRows().map((r) => r.mixed),
    ["1", "2", "notanumber"],
  );
});

test("Frame.fromCSV: large integers beyond Number.MAX_SAFE_INTEGER stay exact via BigInt, unlike a Number()-based parser", () => {
  const big = "9007199254740993"; // MAX_SAFE_INTEGER + 2, unrepresentable exactly as a JS number
  const frame = Frame.fromCSV(`id\n${big}\n`);
  assert.equal(frame.schema[0]?.dtype, "int64");
  assert.equal(frame.toRows()[0]?.id, BigInt(big));
});

test("Frame.fromCSV: empty cells become null, not the empty string or NaN", () => {
  const frame = Frame.fromCSV("id,name\n1,\n,beta\n");
  const rows = frame.toRows();
  assert.equal(rows[0]?.name, null);
  assert.equal(rows[1]?.id, null);
});

test("Frame.fromCSV: an all-empty column infers utf8 (no numeric/bool evidence either way)", () => {
  const frame = Frame.fromCSV("id,blank\n1,\n2,\n");
  assert.equal(frame.schema[1]?.dtype, "utf8");
});

test("Frame.fromCSV: quoted fields with embedded commas and doubled-quote escapes parse per RFC 4180", () => {
  const frame = Frame.fromCSV('name,note\n"Smith, John","says ""hi"""\n');
  const rows = frame.toRows();
  assert.equal(rows[0]?.name, "Smith, John");
  assert.equal(rows[0]?.note, 'says "hi"');
});

test("Frame.fromCSV: CRLF and LF line endings both parse to the same rows", () => {
  const crlf = Frame.fromCSV("a,b\r\n1,2\r\n3,4\r\n");
  const lf = Frame.fromCSV("a,b\n1,2\n3,4\n");
  assert.deepEqual(crlf.toRows(), lf.toRows());
});

test("Frame.fromCSV: rejects a ragged row with a clear error rather than silently padding", () => {
  assert.throws(() => Frame.fromCSV("a,b\n1,2\n3\n"), /Row 2 has 1 fields, but the header has 2/);
});

test("Frame.fromCSV: rejects an unterminated quoted field", () => {
  assert.throws(() => Frame.fromCSV('a,b\n"unterminated,2\n'), /Unterminated quoted field/);
});

test("Frame.fromCSV -> .toCSV() round-trips a simple table", () => {
  const original = "id,name,active\n1,alpha,true\n2,beta,false\n";
  const frame = Frame.fromCSV(original);
  assert.equal(frame.toCSV(), original);
});

/** What the call that the error for `text` prints gives. */
function followAdvice(text: string): Frame {
  try {
    Frame.fromCSV(text);
  } catch (e) {
    const code = /: (Frame\.fromCSV\(text, .*)$/.exec((e as Error).message);
    assert.ok(code, (e as Error).message);
    return new Function("Frame", "text", `return ${code[1]}`)(Frame, text) as Frame;
  }
  throw new Error("fromCSV did not throw");
}

test("Frame.fromCSV: the error for a repeated or empty name prints a call that reads the file (issue #230)", () => {
  assert.throws(() => Frame.fromCSV("a,b,,\n1,2,,\n"), {
    message:
      'Frame.fromCSV: more than one column is called "". Pass names to use in place of the header row: ' +
      'Frame.fromCSV(text, { header: ["a","b","column_3","column_4"] }).drop("column_3", "column_4")',
  });
  assert.deepEqual(followAdvice("a,b,,\n1,2,,\n3,4,,\n").toRows(), [{ a: 1n, b: 2n }, { a: 3n, b: 4n }]);
  assert.deepEqual(followAdvice("a,b,,\n1,2,x,\n").toRows(), [{ a: 1n, b: 2n, column_3: "x" }], "a column with data is kept");
  assert.deepEqual(followAdvice("a,b,a,a_2\n1,2,3,4\n").toRows(), [{ a: 1n, b: 2n, a_3: 3n, a_2: 4n }]);
  assert.deepEqual(followAdvice('"say ""hi""",x,x\n1,2,3\n').toRows(), [{ 'say "hi"': 1n, x: 2n, x_2: 3n }]);
  assert.deepEqual(followAdvice(",,column_2\n1,2,3\n").toRows(), [{ column_1: 1n, column_2_2: 2n, column_2: 3n }]);
  assert.deepEqual(followAdvice("a,a\n").columns, ["a", "a_2"]);
});

test("Frame.fromCSV: `header` replaces the header row, and with hasHeader: false the first row is data", () => {
  const header = ["x", "y"];
  assert.deepEqual(Frame.fromCSV("1,2\n3,4\n", { header }).toRows(), [{ x: 3n, y: 4n }]);
  assert.deepEqual(Frame.fromCSV("1,2\n3,4\n", { header, hasHeader: false }).toRows(), [{ x: 1n, y: 2n }, { x: 3n, y: 4n }]);
  assert.deepEqual(Frame.fromCSV("a,b\n1,2\n", { hasHeader: true }).toRows(), [{ a: 1n, b: 2n }]);
  assert.deepEqual(Frame.fromCSV("", { header, hasHeader: false }).columns, header);
  assert.throws(() => Frame.fromCSV("1,2\n", { hasHeader: false }), /Frame\.fromCSV\(text, \{ hasHeader: false, header: \["column_1","column_2"\] \}\)/);
  assert.throws(() => Frame.fromCSV("a,b,c\n1,2,3\n", { header }), /`header` has 2 names, but the header row of the file has 3 fields/);
  assert.throws(() => Frame.fromCSV("1,2,3\n", { header, hasHeader: false }), /`header` has 2 names, but the first row of the file has 3 fields/);
  assert.throws(() => Frame.fromCSV("a,b\n1,2\n", { header: ["x", "x"] }), /more than one column is called "x" \(columns: x, x\)\. Give every name in `header` once/);
  assert.throws(() => Frame.fromCSV("1,2\n3\n", { header, hasHeader: false }), /Row 2 has 1 fields, but the first row has 2/);
  for (const wrong of [false, true, "x,y"]) assert.throws(() => Frame.fromCSV("a,b\n1,2\n", { header: wrong as never }), /`header` must be an array/);
});

test("Frame.fromCSV: one byte order mark at the start of the text is left out (issue #251)", () => {
  const M = "\ufeff";
  const plain = Frame.fromCSV(`${M}id,x\n1,2\n`);
  assert.deepEqual(plain.columns, ["id", "x"]);
  assert.deepEqual(plain.getSeries("id").toArray(), [1n]);
  assert.deepEqual(Frame.fromCSV(`${M}"id",x\n1,2\n`).columns, ["id", "x"]);
  assert.deepEqual(Frame.fromCSV(`${M}"a,b",x\n1,2\n`).columns, ["a,b", "x"]);
  assert.throws(() => Frame.fromCSV(`${M}id,id\n1,2\n`), /more than one column is called "id"/);
  const data = Frame.fromCSV(`${M}1,2\n3,4\n`, { header: ["a", "b"], hasHeader: false });
  assert.deepEqual(data.schema.map((c) => c.dtype), ["int64", "int64"]);
  assert.deepEqual(data.toRows(), [{ a: 1n, b: 2n }, { a: 3n, b: 4n }]);
  assert.throws(() => Frame.fromCSV(M), /Need at least a header row/);
  // Only one, and only at the start.
  assert.deepEqual(Frame.fromCSV(`${M}${M}id,${M}x\n${M}a,b\n`).toRows(), [{ [`${M}id`]: `${M}a`, [`${M}x`]: "b" }]);
});

test("Frame.toCSV: a first name that starts with a byte order mark reads back (issue #251)", () => {
  const M = "\ufeff";
  for (const names of [[`${M}id`, "x"], [M, "x"], [`${M}a,"b"`, "x"], ["id", `${M}x`]]) {
    const frame = Frame.fromCSV("p,q\n1,2\n", { header: names });
    assert.deepEqual(frame.columns, names);
    assert.deepEqual(Frame.fromCSV(frame.toCSV()).columns, names);
  }
  assert.equal(Frame.fromCSV("p,q\n1,2\n", { header: [`${M}id`, "x"] }).toCSV(), `"${M}id",x\n1,2\n`);
  assert.equal(Frame.fromCSV("p,q\n1,2\n", { header: ["id", `${M}x`] }).toCSV(), `id,${M}x\n1,2\n`);
});

test("Frame.fromCSV: names that are not strings, and null for the options (issue #251)", () => {
  const read = (header: readonly unknown[]) => () => Frame.fromCSV("a,b\n1,2\n", { header: header as never });
  assert.throws(read(["x", undefined]), { name: "TypeError", message: "Frame.fromCSV: every name in `header` must be a string, but name 2 is undefined." });
  assert.throws(read([null, "y"]), { name: "TypeError", message: "Frame.fromCSV: every name in `header` must be a string, but name 1 is null." });
  assert.throws(read(["x", 2]), { name: "TypeError", message: "Frame.fromCSV: every name in `header` must be a string, but name 2 is of type number." });
  assert.throws(read(new Array(2)), /name 1 is undefined/);
  assert.deepEqual(Frame.fromCSV("a,b\n1,2\n", null).toRows(), [{ a: 1n, b: 2n }]);
});
