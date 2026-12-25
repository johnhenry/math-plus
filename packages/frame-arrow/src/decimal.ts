/**
 * decimal128 values. A cell is its exact decimal text with all of the column's fraction digits (`"1.10"` for scale 2),
 * because a `number` cannot hold 38 digits and would turn 0.1 into a binary fraction. Arrow stores the unscaled
 * integer (110n) in 16 little-endian bytes and leaves the scale to the type.
 */
import type { Decimal } from "apache-arrow";

/** `unscaled` divided by 10 to the power `scale`, as an expression sees a decimal cell. */
export class DecimalValue {
  readonly unscaled: bigint;
  readonly scale: number;

  constructor(unscaled: bigint, scale: number) {
    this.unscaled = unscaled;
    this.scale = scale;
  }

  /** The decimal text with exactly `scale` fraction digits. */
  toString(): string {
    const digits = String(this.unscaled < 0n ? -this.unscaled : this.unscaled).padStart(this.scale + 1, "0");
    const whole = digits.slice(0, digits.length - this.scale);
    return `${this.unscaled < 0n ? "-" : ""}${whole}${this.scale > 0 ? `.${digits.slice(-this.scale)}` : ""}`;
  }

  toJSON(): string {
    return this.toString();
  }

  /** The unscaled integer of the same value at another scale, or undefined when digits would be lost. */
  unscaledAt(scale: number): bigint | undefined {
    if (scale >= this.scale) return this.unscaled * 10n ** BigInt(scale - this.scale);
    const divisor = 10n ** BigInt(this.scale - scale);
    return this.unscaled % divisor === 0n ? this.unscaled / divisor : undefined;
  }

  /** The shortest text of the value: the same for two decimals exactly when they are equal, whatever their scales. */
  canonical(): string {
    let { unscaled, scale } = this;
    while (scale > 0 && unscaled % 10n === 0n) {
      unscaled /= 10n;
      scale--;
    }
    return new DecimalValue(unscaled, scale).toString();
  }
}

/** The decimal value of a decimal text, an integer or a finite number (as its shortest text, so `0.1` is one tenth);
 * undefined for anything else. */
export function toDecimal(value: unknown): DecimalValue | undefined {
  if (value instanceof DecimalValue) return value;
  if (typeof value === "bigint") return new DecimalValue(value, 0);
  if (typeof value !== "string" && typeof value !== "number") return undefined;
  const match = /^([+-]?)(\d+)(?:\.(\d+))?(?:e([+-]?\d{1,3}))?$/i.exec(String(value));
  if (!match) return undefined;
  const [, sign, whole, fraction = "", exponent = "0"] = match;
  const unscaled = BigInt(`${whole}${fraction}`) * (sign === "-" ? -1n : 1n);
  const scale = fraction.length - Number(exponent);
  return scale >= 0 ? new DecimalValue(unscaled, scale) : new DecimalValue(unscaled * 10n ** BigInt(-scale), 0);
}

/** Order of two values of which at least one is a decimal: negative, zero or positive, or NaN when unordered. */
export function compareDecimal(a: unknown, b: unknown): number {
  const [x, y] = [toDecimal(a), toDecimal(b)];
  if (x && y) {
    const scale = Math.max(x.scale, y.scale);
    const [p, q] = [x.unscaledAt(scale) as bigint, y.unscaledAt(scale) as bigint];
    return p < q ? -1 : p > q ? 1 : 0;
  }
  const other = x ? b : a;
  if (typeof other !== "number") throw new TypeError(`cannot compare a decimal128 value with ${JSON.stringify(other)}`);
  return (x ? -1 : 1) * other; // NaN or an infinity
}

/** The unscaled integer of the decimal cell at `index` of a chunk's own rows. */
export function unscaledAt(values: Uint32Array, index: number): bigint {
  const word = (k: number) => BigInt(values[index * 4 + k] as number) << BigInt(32 * k);
  return BigInt.asIntN(128, word(0) | word(1) | word(2) | word(3));
}

/** Write a value into the cell at `index`, or throw when the type cannot hold it exactly. */
export function writeDecimal(data: Uint32Array, index: number, value: unknown, { precision, scale }: Decimal): void {
  const decimal = toDecimal(value);
  if (!decimal) throw new TypeError(`a decimal128 value must be a decimal text such as "1.10", got ${String(value)}`);
  const unscaled = decimal.unscaledAt(scale);
  if (unscaled === undefined || !fitsPrecision(unscaled, precision)) {
    throw new RangeError(`${decimal} does not fit in decimal128(${precision}, ${scale}) (precision, scale)`);
  }
  for (let k = 0; k < 4; k++) data[index * 4 + k] = Number(BigInt.asUintN(32, unscaled >> BigInt(32 * k)));
}

export function fitsPrecision(unscaled: bigint, precision: number): boolean {
  const limit = 10n ** BigInt(precision);
  return unscaled < limit && unscaled > -limit;
}
