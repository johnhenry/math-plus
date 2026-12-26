/**
 * Plan execution: column pruning + predicate pushdown, then materialization.
 *
 * `requiredInputColumns(node, wanted)` answers "given that a consumer wants
 * these OUTPUT columns from `node`, which columns does `node.input` need to
 * produce them?" — recursing this top-down from whatever a terminal accessor
 * asked for (see plan.ts's module doc) is what makes pruning real: by the
 * time execution reaches the `source` leaf, `wanted` has been narrowed to
 * exactly the columns some downstream consumer can actually observe, and
 * `Table.select()` (zero-copy — it slices the field list, never decodes
 * column values) is used to drop the rest before anything touches them.
 *
 * `execute(node, wanted)` does the actual bottom-up materialization.
 *
 * `join` is the one exception: both input plans are executed with
 * `wanted: "all"` regardless of what the join's own consumer asked for.
 * Pushing pruning through a join needs to track which output columns came
 * from which side across renames/suffixing and is a well-defined but
 * separable piece of work; v1 scopes it out (see plan.ts's doc comment) —
 * everything else (select/drop/rename/withColumns/filter/sortBy/limit/
 * slice/groupBy/concat/fillNull/dropNull) prunes fully.
 */
import { type DataType, type Field, Schema, type Table, type Vector } from "apache-arrow";
import { columnToArray, keyValueAt } from "./access.ts";
import { describeField } from "./dtype.ts";
import { AggExpr, ColumnExpr } from "./expr.ts";
import { aggregateInput, evalRowwise, reduceGroup } from "./eval-expr.ts";
import { concatSchema } from "./concat-schema.ts";
import { withReadableIndices } from "./ipc-dictionaries.ts";
import { keyText, rightKeyAsLeft } from "./join-key.ts";
import { planArrowSchema, planColumnNames, type PlanNode, type Wanted } from "./plan.ts";
import { checkedNames, renamed } from "./plan-names.ts";
import { fieldFor, inferExprType } from "./schema-infer.ts";
import { hasMarks } from "./text-marks.ts";
import { buildVector, gatherRows, tableOf } from "./vector-build.ts";

export type { Wanted } from "./plan.ts";

/** What must `node`'s single input supply, given that `wanted` is requested from `node` itself. */
function requiredInputColumns(
  node: Extract<PlanNode, { input: PlanNode }>,
  wanted: Wanted,
): Wanted {
  switch (node.kind) {
    case "select": {
      return wanted === "all"
        ? new Set(node.columns)
        : new Set([...wanted].filter((c) => node.columns.includes(c)));
    }
    case "drop":
    case "limit":
    case "slice":
      return wanted; // these never add/remove column *requirements* beyond what's asked

    case "rename": {
      if (wanted === "all") return "all";
      const inverse = new Map<string, string>();
      for (const [oldName, newName] of Object.entries(node.mapping)) inverse.set(newName, oldName);
      return new Set([...wanted].map((name) => inverse.get(name) ?? name));
    }

    case "withColumns": {
      if (wanted === "all") return "all"; // every passthrough input column is needed
      const req = new Set<string>();
      for (const name of wanted) {
        const expr = node.exprs.get(name);
        if (expr) {
          for (const c of expr.requiredColumns()) req.add(c);
        } else {
          req.add(name); // passthrough
        }
      }
      return req;
    }

    case "filter": {
      const predCols = node.predicate.requiredColumns();
      if (wanted === "all") return "all";
      return new Set([...wanted, ...predCols]);
    }

    case "sortBy": {
      const keyCols = node.keys.map((k) => k.column);
      if (wanted === "all") return "all";
      return new Set([...wanted, ...keyCols]);
    }

    case "dropNull": {
      if (!node.columns) return "all"; // must inspect every column's nullity
      if (wanted === "all") return "all";
      return new Set([...wanted, ...node.columns]);
    }

    case "fillNull":
      return wanted; // only touches columns already in `wanted`

    case "aggregate": {
      const req = new Set<string>(node.keys);
      const names = wanted === "all" ? [...node.keys, ...node.aggs.keys()] : [...wanted];
      for (const name of names) {
        if (node.keys.includes(name)) continue;
        const expr = node.aggs.get(name);
        if (expr) for (const c of expr.requiredColumns()) req.add(c);
      }
      return req;
    }
  }
}

function isFillMap(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v) && !(v instanceof Date);
}

/** `Table.slice` throws on a table without a record batch, such as `new Table(schema)`. */
const sliceRows = (table: Table, start: number, end?: number): Table => (table.batches.length === 0 ? table : table.slice(start, end));

export function execute(node: PlanNode, wanted: Wanted): Table {
  switch (node.kind) {
    case "source": {
      if (wanted === "all") return node.table;
      const names = (node.table.schema.names as string[]).filter((n) => (wanted as ReadonlySet<string>).has(n));
      return node.table.select(names);
    }

    case "lazySource":
      // resolveLazySources() (below) always rewrites every "lazySource" leaf
      // into a "source" node before collectPlanAsync() calls execute() on
      // the result -- reaching this case means the SYNCHRONOUS collect()/a
      // terminal accessor was called directly on a Frame whose plan still
      // has an unresolved lazy source (e.g. built via scanParquetLazy).
      throw new Error(
        "this Frame contains an unresolved lazy source (e.g. from scanParquetLazy) -- " +
          "use collectAsync() instead of collect(), or await a terminal accessor's async equivalent",
      );

    case "select": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      return input.select([...new Set(node.columns)].filter((c) => wanted === "all" || wanted.has(c)));
    }

    case "drop": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const drop = new Set(node.columns);
      const keep = (input.schema.names as string[]).filter((n) => !drop.has(n));
      return input.select(keep);
    }

    case "rename": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const cols = new Map<string, Vector>();
      for (const name of input.schema.names as string[]) {
        const outName = renamed(node.mapping, name);
        cols.set(outName, input.getChild(name) as Vector);
      }
      return tableOf(cols, input.numRows);
    }

    case "withColumns": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const outputNames = wanted === "all" ? planColumnNames(node) : [...wanted];
      const cols = new Map<string, Vector>();
      for (const name of outputNames) {
        const expr = node.exprs.get(name);
        if (expr instanceof ColumnExpr) {
          // A plain copy: evaluating it would turn a timestamp into epoch-ms numbers.
          fieldFor(input.schema, expr.name); // throws for an unknown column
          cols.set(name, input.getChild(expr.name) as Vector);
        } else if (expr) {
          const values = evalRowwise(expr, input);
          const type = inferExprType(expr, input.schema);
          cols.set(name, buildVector(values, type));
        } else {
          const v = input.getChild(name);
          if (!v) throw new Error(`withColumns: no such passthrough column "${name}"`);
          cols.set(name, v);
        }
      }
      return tableOf(cols, input.numRows);
    }

    case "filter": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const mask = evalRowwise(node.predicate, input) as (boolean | null)[];
      const indices: number[] = [];
      for (let i = 0; i < mask.length; i++) if (mask[i] === true) indices.push(i);
      const gathered = gatherRows(input, indices);
      return wanted === "all" ? gathered : gathered.select([...wanted]);
    }

    case "sortBy": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const keyArrays = node.keys.map((k) => {
        const v = input.getChild(k.column);
        if (!v) throw new Error(`sortBy: no such column "${k.column}"`);
        const arr: unknown[] = new Array(v.length);
        const marks = hasMarks(v);
        for (let i = 0; i < v.length; i++) arr[i] = keyValueAt(v, i, marks);
        return { values: arr, descending: !!k.descending };
      });
      const indices = Array.from({ length: input.numRows }, (_, i) => i);
      indices.sort((ia, ib) => {
        for (const { values, descending } of keyArrays) {
          const a = values[ia];
          const b = values[ib];
          const an = a === null || a === undefined;
          const bn = b === null || b === undefined;
          if (an && bn) continue;
          if (an) return 1; // nulls sort last regardless of direction (documented v1 convention)
          if (bn) return -1;
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          let cmp = (a as any) < (b as any) ? -1 : (a as any) > (b as any) ? 1 : 0;
          if (descending) cmp = -cmp;
          if (cmp !== 0) return cmp;
        }
        return 0;
      });
      const gathered = gatherRows(input, indices);
      return wanted === "all" ? gathered : gathered.select([...wanted]);
    }

    case "limit": {
      const input = execute(node.input, wanted);
      return sliceRows(input, 0, Math.min(node.n, input.numRows));
    }

    case "slice": {
      const input = execute(node.input, wanted);
      return sliceRows(input, node.start, node.end);
    }

    case "dropNull": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const checkCols = node.columns ?? (input.schema.names as string[]);
      const vectors = checkCols.map((c) => {
        const v = input.getChild(c);
        if (!v) throw new Error(`dropNull: no such column "${c}"`);
        return v;
      });
      const indices: number[] = [];
      for (let i = 0; i < input.numRows; i++) {
        if (vectors.every((v) => v.isValid(i))) indices.push(i);
      }
      const gathered = gatherRows(input, indices);
      return wanted === "all" ? gathered : gathered.select([...wanted]);
    }

    case "fillNull": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const isMap = isFillMap(node.value);
      const cols = new Map<string, Vector>();
      for (const field of input.schema.fields as Field[]) {
        const name = field.name;
        const vector = input.getChild(name) as Vector;
        const fillValue = !isMap ? node.value : Object.hasOwn(node.value as object, name) ? (node.value as Record<string, unknown>)[name] : undefined;
        if (fillValue === undefined) {
          cols.set(name, vector);
          continue;
        }
        const desc = describeField(field);
        const values = columnToArray(vector, desc.dtype).map((v) => (v === null ? fillValue : v));
        cols.set(name, buildVector(values, field.type));
      }
      return tableOf(cols, input.numRows);
    }

    case "aggregate": {
      const inputWanted = requiredInputColumns(node, wanted);
      const input = execute(node.input, inputWanted);
      const outputNames = wanted === "all" ? [...node.keys, ...node.aggs.keys()] : [...wanted];
      const wantedAggNames = outputNames.filter((n) => !node.keys.includes(n));

      const keyVectors = node.keys.map((k) => {
        const v = input.getChild(k);
        if (!v) throw new Error(`groupBy: no such column "${k}"`);
        return v;
      });

      const keyColumns = keyVectors.map((v, k) => {
        const { dtype } = describeField(fieldFor(input.schema, node.keys[k] as string));
        return { type: v.type as DataType, values: columnToArray(v, dtype) };
      });
      const groups = new Map<string, number[]>(); // row indices, in order of first appearance
      for (let i = 0; i < input.numRows; i++) {
        const key = keyColumns.map(({ type, values }) => keyText(values[i], type)).join(" ");
        const rows = groups.get(key);
        if (rows) rows.push(i);
        else groups.set(key, [i]);
      }

      const aggValueArrays = new Map<string, unknown[] | null>();
      for (const name of wantedAggNames) {
        const expr = node.aggs.get(name);
        if (!expr) throw new Error(`groupBy: no such aggregate "${name}"`);
        if (!(expr instanceof AggExpr)) {
          throw new Error(
            `groupBy().aggregate(): "${name}" must be built from fn.count/sum/mean/stddev, not a plain Expr`,
          );
        }
        aggValueArrays.set(name, aggregateInput(expr, input));
      }

      const cols = new Map<string, Vector>();
      const firstRows = [...groups.values()].map((rows) => rows[0] as number);
      node.keys.forEach((k, ki) => {
        const { type, values } = keyColumns[ki] as (typeof keyColumns)[number];
        cols.set(k, buildVector(firstRows.map((i) => values[i]), type));
      });
      for (const name of wantedAggNames) {
        const expr = node.aggs.get(name) as AggExpr;
        const values = aggValueArrays.get(name) ?? null;
        const reduced = [...groups.values()].map((rows) => reduceGroup(expr.op, values, rows));
        cols.set(name, buildVector(reduced, inferExprType(expr, input.schema)));
      }
      return tableOf(cols, groups.size);
    }

    case "join": {
      const leftTable = execute(node.left, "all");
      const rightTable = execute(node.right, "all");
      const keys = typeof node.options.on === "string" ? [node.options.on] : [...node.options.on];
      const how = node.options.how ?? "inner";
      const suffix = node.options.suffix ?? "_right";

      const leftKeyVectors = keys.map((k) => {
        const v = leftTable.getChild(k);
        if (!v) throw new Error(`join: no such column "${k}" on the left frame`);
        return v;
      });
      const rightKeyVectors = keys.map((k) => {
        const v = rightTable.getChild(k);
        if (!v) throw new Error(`join: no such column "${k}" on the right frame`);
        return v;
      });

      const stored = (table: Table): Map<string, unknown[]> =>
        new Map(
          (table.schema.fields as Field[]).map((f) => [
            f.name,
            columnToArray(table.getChild(f.name) as Vector, describeField(f).dtype),
          ]),
        );
      const leftValues = stored(leftTable);
      const rightValues = stored(rightTable);

      /** One text per row; two rows have equal keys exactly when their texts are equal. A row with a null key component
       * has none (null), so it matches nothing: NULL never equals NULL in a join (standard SQL/Arrow semantics). */
      const keyTexts = (rows: number, values: Map<string, unknown[]>, own: readonly Vector[], other: readonly Vector[]) => {
        const columns = keys.map((k) => values.get(k) as unknown[]);
        return Array.from({ length: rows }, (_, i) =>
          columns.some((c) => c[i] === null || c[i] === undefined)
            ? null
            : columns.map((c, k) => keyText(c[i], (own[k] as Vector).type, (other[k] as Vector).type)).join(" "),
        );
      };
      const leftKeyTexts = keyTexts(leftTable.numRows, leftValues, leftKeyVectors, rightKeyVectors);
      const rightKeyTexts = keyTexts(rightTable.numRows, rightValues, rightKeyVectors, leftKeyVectors);

      const rightByKey = new Map<string, number[]>();
      for (let i = 0; i < rightTable.numRows; i++) {
        const ks = rightKeyTexts[i] as string | null;
        if (ks === null) continue;
        let arr = rightByKey.get(ks);
        if (!arr) {
          arr = [];
          rightByKey.set(ks, arr);
        }
        arr.push(i);
      }

      const leftIdx: number[] = []; // -1 sentinel: no matching left row (right/outer-only rows)
      const rightIdx: (number | null)[] = [];
      const matchedRight = new Set<number>();
      for (let i = 0; i < leftTable.numRows; i++) {
        const ks = leftKeyTexts[i] as string | null;
        const matches = ks === null ? undefined : rightByKey.get(ks);
        if (matches && matches.length > 0) {
          for (const rj of matches) {
            leftIdx.push(i);
            rightIdx.push(rj);
            matchedRight.add(rj);
          }
        } else if (how === "left" || how === "outer") {
          leftIdx.push(i);
          rightIdx.push(null);
        }
      }
      if (how === "right" || how === "outer") {
        for (let rj = 0; rj < rightTable.numRows; rj++) {
          if (!matchedRight.has(rj)) {
            leftIdx.push(-1);
            rightIdx.push(rj);
          }
        }
      }

      const rowCount = leftIdx.length;
      const leftNames = new Set(leftTable.schema.names as string[]);
      const cols = new Map<string, Vector>();

      for (const field of leftTable.schema.fields as Field[]) {
        const desc = describeField(field);
        const values = leftValues.get(field.name) as unknown[];
        let rightKeyValues: unknown[] | null = null;
        let rightDesc = desc;
        if (keys.includes(field.name)) {
          const rField = (rightTable.schema.fields as Field[]).find((f) => f.name === field.name);
          if (rField) {
            rightDesc = describeField(rField);
            rightKeyValues = rightValues.get(field.name) as unknown[];
          }
        }
        const gathered: unknown[] = new Array(rowCount);
        for (let r = 0; r < rowCount; r++) {
          const li = leftIdx[r] as number;
          if (li >= 0) {
            gathered[r] = values[li];
          } else if (rightKeyValues) {
            const rj = rightIdx[r];
            gathered[r] = rj === null || rj === undefined ? null : rightKeyAsLeft(rightKeyValues[rj], rightDesc, desc);
          } else {
            gathered[r] = null;
          }
        }
        cols.set(field.name, buildVector(gathered, field.type));
      }

      for (const field of rightTable.schema.fields as Field[]) {
        if (keys.includes(field.name)) continue;
        const outName = leftNames.has(field.name) ? field.name + suffix : field.name;
        const values = rightValues.get(field.name) as unknown[];
        const gathered: unknown[] = new Array(rowCount);
        for (let r = 0; r < rowCount; r++) {
          const rj = rightIdx[r];
          gathered[r] = rj === null || rj === undefined ? null : values[rj];
        }
        cols.set(outName, buildVector(gathered, field.type));
      }

      const joined = tableOf(cols, rowCount);
      return wanted === "all" ? joined : joined.select([...wanted]);
    }

    case "concat": {
      if (node.inputs.length === 0) throw new Error("Frame.concat: no frames given");
      // The whole planned schema is checked, also the columns that nothing uses, as `.schema` does (issue #209).
      const names = (planArrowSchema(node).names as string[]).filter((n) => wanted === "all" || wanted.has(n));
      const tables = node.inputs.map((n) => execute(n, wanted));
      // apache-arrow 21.2.0's Table.concat() breaks getChild() ("Vector
      // constructor expects an Array of Data instances") once ANY concatenated
      // input has zero rows — reproducible directly against apache-arrow, no
      // frame-arrow logic involved (issue #31). numRows is unaffected, so this
      // surfaces later, at whatever terminal accessor first calls getChild().
      // Filter zero-row tables out before concatenating; if every input is
      // empty, return the first one as-is (still the right schema, nothing to
      // concat).
      // Table.concat() pairs columns by position, but a pruned input may return them in another order than its schema,
      // and groupBy also returns the keys that are not wanted.
      const selected = tables.map((t) => t.select(names));
      concatSchema(selected.map((t) => t.schema)); // a lazy source may return other types than it announced
      const nonEmpty = selected.filter((t) => t.numRows > 0);
      if (nonEmpty.length === 0) return selected[0] as Table;
      const [first, ...rest] = nonEmpty as [Table, ...Table[]];
      return rest.length > 0 ? first.concat(...rest) : first;
    }
  }
}

/** Public entry point: materialize a plan node's full declared output. */
export function collectPlan(node: PlanNode): Table {
  checkedNames(node);
  return execute(node, "all");
}

/**
 * Async pre-pass for `Frame.collectAsync()` (issue #32) — rewrites every
 * `"lazySource"` leaf in `node`'s tree into a real `"source"` node (its
 * `read(wanted)` awaited and the result wrapped), honoring the EXACT same
 * per-node-kind pruning `requiredInputColumns()`/`execute()` already
 * implement, by literally reusing `requiredInputColumns()` here instead of
 * re-deriving the rules. The rest of the tree is copied structurally
 * unchanged (a node with no lazy source anywhere below it comes back
 * identical, just a new object).
 *
 * Deliberately does NOT reimplement any of `execute()`'s actual Arrow
 * manipulation (select/filter/join/aggregate/...) — this only resolves
 * WHICH DATA gets fetched and with WHICH COLUMN SET, exactly mirroring
 * execute()'s own top-down wanted-propagation; the real materialization
 * still happens via the single, already-tested, unmodified `execute()`
 * once every lazy leaf has been replaced.
 */
async function resolveLazySources(node: PlanNode, wanted: Wanted): Promise<PlanNode> {
  switch (node.kind) {
    case "source":
      return node; // nothing lazy here, structurally unchanged

    case "lazySource": {
      const table = withReadableIndices(await node.read(wanted));
      if (wanted === "all") return { kind: "source", table };
      // A plan step above may still name a pruned column, in a computed column that nothing uses, and the planned schema
      // needs its type.
      const fields = (node.schema.fields as Field[]).filter((f) => !wanted.has(f.name) || (table.schema.names as string[]).includes(f.name));
      return { kind: "source", table, schema: new Schema(fields, node.schema.metadata) };
    }

    case "join": {
      // Matches execute()'s own "join" case: both sides are always resolved
      // with wanted="all", regardless of what the join's own consumer
      // asked for (v1 doesn't push pruning through a join — see plan.ts).
      const [left, right] = await Promise.all([
        resolveLazySources(node.left, "all"),
        resolveLazySources(node.right, "all"),
      ]);
      return { ...node, left, right };
    }

    case "concat": {
      // Matches execute()'s own "concat" case: every input is resolved with
      // the SAME wanted concat itself was asked for (no narrowing).
      const inputs = await Promise.all(node.inputs.map((n) => resolveLazySources(n, wanted)));
      return { ...node, inputs };
    }

    default: {
      // Every remaining PlanNode kind has exactly one `.input` — the same
      // `Extract<PlanNode, {input: PlanNode}>` shape requiredInputColumns()
      // itself is typed against.
      const inputWanted = requiredInputColumns(node, wanted);
      const input = await resolveLazySources(node.input, inputWanted);
      return { ...node, input };
    }
  }
}

/** Async public entry point (issue #32): like `collectPlan`, but resolves any lazy sources in the tree first. Safe to call on a plan with NO lazy sources too — `resolveLazySources` just returns it structurally unchanged in that case, so this is a strict superset of `collectPlan`, never slower in spirit, only in the (currently unavoidable) cost of one extra tree walk. */
export async function collectPlanAsync(node: PlanNode): Promise<Table> {
  checkedNames(node); // before anything is read
  const resolved = await resolveLazySources(node, "all");
  return execute(resolved, "all");
}
