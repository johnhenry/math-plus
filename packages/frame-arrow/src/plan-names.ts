/**
 * The check that every step of a plan names columns that exist, and that no step makes two columns with one name
 * (issues #230, #231). A row and a table hold a name only once, so the second column would be lost without an error.
 *
 * It walks the names only, before anything is read or executed, so it finds a mistake also in a column that nothing uses
 * later. An expression (`withColumns`, `filter`, `aggregate`) is not checked here: it throws for an unknown column itself
 * when its type or its value is needed.
 */
import type { PlanNode } from "./plan.ts";

const list = (names: readonly string[]): string => names.join(", ");

/** The first name that occurs twice. */
export function firstRepeated(names: readonly string[]): string | undefined {
  const seen = new Set<string>();
  return names.find((name) => seen.size === seen.add(name).size);
}

function mustExist(step: string, wanted: readonly string[], names: readonly string[], where = ""): void {
  const existing = new Set(names);
  const missing = wanted.find((name) => !existing.has(name));
  if (missing !== undefined) throw new Error(`${step}: no such column "${missing}"${where} (available: ${list(names)})`);
}

/** Throws when a table from outside has two columns with one name. */
export function refuseRepeatedNames(step: string, names: readonly string[], advice: string): void {
  const name = firstRepeated(names);
  if (name !== undefined) throw new Error(`${step}: more than one column is called "${name}" (columns: ${list(names)}). ${advice}`);
}

/** The new name of a column. `mapping` is a caller's object, so a column called "toString" must not find the inherited one. */
export function renamed(mapping: Readonly<Record<string, string>>, name: string): string {
  return Object.hasOwn(mapping, name) ? (mapping[name] ?? name) : name;
}

/** The column names of a join: the left ones, then the right ones without the keys, with `suffix` where the left has the name. */
function joinNames(left: readonly string[], right: readonly string[], keys: readonly string[], suffix: string): string[] {
  const taken = new Set(left);
  return [...left, ...right.filter((n) => !keys.includes(n)).map((n) => (taken.has(n) ? n + suffix : n))];
}

/** The output column names of `node`, once every step below it is checked. */
export function checkedNames(node: PlanNode): string[] {
  switch (node.kind) {
    case "source":
      return (node.schema ?? node.table.schema).names as string[];

    case "lazySource":
      return node.schema.names as string[];

    case "select":
      mustExist("select", node.columns, checkedNames(node.input));
      return [...new Set(node.columns)];

    case "drop": {
      const names = checkedNames(node.input);
      mustExist("drop", node.columns, names);
      const dropped = new Set(node.columns);
      return names.filter((n) => !dropped.has(n));
    }

    case "rename": {
      const names = checkedNames(node.input);
      mustExist("rename", Object.keys(node.mapping), names);
      const out = names.map((n) => renamed(node.mapping, n));
      const twice = firstRepeated(out);
      if (twice !== undefined) {
        const from = names.filter((_, i) => out[i] === twice).map((n) => `"${n}"`);
        throw new Error(`rename: the columns ${from.join(" and ")} would both be called "${twice}". Rename or drop() one of them first.`);
      }
      return out;
    }

    case "withColumns":
      return [...new Set([...checkedNames(node.input), ...node.exprs.keys()])];

    case "sortBy": {
      const names = checkedNames(node.input);
      mustExist("sortBy", node.keys.map((k) => k.column), names);
      return names;
    }

    case "dropNull": {
      const names = checkedNames(node.input);
      mustExist("dropNull", node.columns ?? [], names);
      return names;
    }

    case "filter":
    case "limit":
    case "slice":
    case "fillNull":
      return checkedNames(node.input);

    case "aggregate": {
      mustExist("groupBy", node.keys, checkedNames(node.input));
      const both = node.keys.find((k) => node.aggs.has(k));
      if (both !== undefined) {
        throw new Error(`groupBy().aggregate(): "${both}" is a key and also the name of an aggregate. Give the aggregate another name.`);
      }
      return [...node.keys, ...node.aggs.keys()];
    }

    case "join": {
      const [left, right] = [checkedNames(node.left), checkedNames(node.right)];
      const keys = typeof node.options.on === "string" ? [node.options.on] : [...node.options.on];
      mustExist("join", keys, left, " on the left frame");
      mustExist("join", keys, right, " on the right frame");
      const out = joinNames(left, right, keys, node.options.suffix ?? "_right");
      const twice = firstRepeated(out);
      if (twice !== undefined) {
        let n = 2;
        while (firstRepeated(joinNames(left, right, keys, `_right${n}`)) !== undefined) n++;
        throw new Error(
          `join: the result would have two columns called "${twice}". Pass another suffix for the columns of the right frame, ` +
            `such as suffix: "_right${n}", or rename() the column in one of the frames first.`,
        );
      }
      return out;
    }

    case "concat": {
      const [first = []] = node.inputs.map(checkedNames);
      return first;
    }
  }
}
