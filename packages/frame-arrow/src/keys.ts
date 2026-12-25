/**
 * Plain objects whose keys are column or field names, which may be any text (issue #240). `row["__proto__"] = v` replaces
 * the prototype of `row` and adds no key, and `row["toString"]` finds the inherited function when there is no such key.
 * Internally columns are collected in a `Map`; these two are for the rows and cells that callers see.
 */

/** Sets an own property, also when `key` is `__proto__` (as `JSON.parse` does). */
export function setKey(object: Record<string, unknown>, key: string, value: unknown): void {
  if (key === "__proto__") Object.defineProperty(object, key, { value, enumerable: true, configurable: true, writable: true });
  else object[key] = value;
}

/** The field `key` of a struct cell, or null when the cell does not have it. */
export function fieldOf(cell: unknown, key: string): unknown {
  if (cell === null || cell === undefined || (key in Object.prototype && !Object.hasOwn(cell as object, key))) return null;
  return (cell as Record<string, unknown>)[key] ?? null;
}
