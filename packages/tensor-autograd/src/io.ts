/**
 * Checkpoint format (issue #42): `writeCheckpoint`/`loadCheckpoint` for the
 * named-tensor dict `Module.stateDict()`/`loadStateDict()` produce/consume.
 *
 * A simple length-prefixed sequence of (name, npy-bytes) pairs, built on
 * `Tensor`'s own `toNpy()`/`fromNpy()` per-tensor serialization -- NOT
 * numpy's real `.npz` format (which is a zip archive of `.npy` files).
 * Adding a zip dependency was out of scope for v1; this is a
 * math-plus-specific container, not numpy-`.npz`-compatible. A future
 * version could add real `.npz` I/O as a separate function if Python
 * interop for checkpoints becomes a concrete need (mirroring how
 * `johnhenry-math-plus-interop`'s `read_ipc`/`read_parquet` already handle the
 * dataframe side of Python interop).
 *
 * Layout: `"MPCK"` magic (4 bytes) + version (1 byte, currently 2) + entry
 * count (u32 LE) + that many `[nameByteLen: u32 LE][npyByteLen: u32 LE]
 * [name utf8 bytes][npy bytes]` entries, back to back.
 *
 * Versions: the byte layout is unchanged between 1 and 2 — the version marks
 * a SEMANTIC change. Version 1 checkpoints were written before issue #123,
 * when `nn.Linear` stored its weight as `[in, out]`; version 2 (written by
 * this build) stores PyTorch's `[out, in]`. `loadCheckpoint` still reads
 * version 1 and tags the returned dict with {@link LEGACY_LINEAR_LAYOUT},
 * which `Module.loadStateDict` honors by transposing every `nn.Linear`
 * weight on load — so old checkpoints keep loading transparently.
 *
 * f16 round-trips (NumPy `<f2`); bf16 has no `.npy` dtype and throws here —
 * use the `@johnhenry/math-plus-tensor-autograd/safetensors` subpath for
 * bf16 and for interop with PyTorch/Hugging Face checkpoints.
 */
import { Tensor } from "@johnhenry/math-plus-tensor-core";

const MAGIC = [0x4d, 0x50, 0x43, 0x4b]; // "MPCK"
const VERSION = 2;
const SUPPORTED_VERSIONS = new Set([1, 2]);

/**
 * Non-enumerable marker on a state dict whose `nn.Linear` weights are in the
 * pre-#123 `[in, out]` layout (set by `loadCheckpoint` on version-1 files).
 * `Module.loadStateDict` transposes Linear weights when it sees it — or when
 * called with `{ legacyLinearLayout: true }`, for old state dicts that
 * travelled some other way than an MPCK file.
 */
export const LEGACY_LINEAR_LAYOUT: unique symbol = Symbol.for("@johnhenry/math-plus-tensor-autograd/legacy-linear-layout");
const HEADER_LEN = 9; // 4 magic + 1 version + 4 count

/** Serialize a named-tensor dict (e.g. from `Module.stateDict()`) to a checkpoint byte buffer. */
export function writeCheckpoint(stateDict: Readonly<Record<string, Tensor>>): Uint8Array {
  const entries = Object.entries(stateDict);
  const encoder = new TextEncoder();
  const parts: Uint8Array[] = [];

  const header = new Uint8Array(HEADER_LEN);
  header.set(MAGIC, 0);
  header[4] = VERSION;
  new DataView(header.buffer).setUint32(5, entries.length, true);
  parts.push(header);

  for (const [name, tensor] of entries) {
    const nameBytes = encoder.encode(name);
    const npyBytes = tensor.toNpy();
    const lenPrefix = new Uint8Array(8);
    const lenView = new DataView(lenPrefix.buffer);
    lenView.setUint32(0, nameBytes.length, true);
    lenView.setUint32(4, npyBytes.length, true);
    parts.push(lenPrefix, nameBytes, npyBytes);
  }

  const total = parts.reduce((sum, p) => sum + p.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

/** Deserialize a checkpoint byte buffer back into a named-tensor dict (e.g. for `Module.loadStateDict()`). Throws a clear error on malformed/truncated/unsupported-version input, rather than silently returning partial or wrong data. */
export function loadCheckpoint(bytes: Uint8Array): Record<string, Tensor> {
  const decoder = new TextDecoder();
  if (bytes.length < HEADER_LEN) {
    throw new Error(`loadCheckpoint: truncated checkpoint (${bytes.length} bytes, need at least ${HEADER_LEN} for the header)`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < MAGIC.length; i++) {
    if (view.getUint8(i) !== MAGIC[i]) {
      throw new Error("loadCheckpoint: not a math-plus checkpoint (bad magic bytes)");
    }
  }
  const version = view.getUint8(4);
  if (!SUPPORTED_VERSIONS.has(version)) {
    throw new Error(`loadCheckpoint: unsupported checkpoint version ${version} (this build supports versions ${[...SUPPORTED_VERSIONS].join(", ")})`);
  }
  const count = view.getUint32(5, true);

  const entries = new Map<string, Tensor>(); // a parameter may be called "constructor" or "__proto__"
  let offset = HEADER_LEN;
  for (let i = 0; i < count; i++) {
    if (offset + 8 > bytes.length) throw new Error(`loadCheckpoint: truncated checkpoint (entry ${i}'s length prefix)`);
    const nameLen = view.getUint32(offset, true);
    const npyLen = view.getUint32(offset + 4, true);
    offset += 8;
    if (offset + nameLen + npyLen > bytes.length) {
      throw new Error(`loadCheckpoint: truncated checkpoint (entry ${i}'s data)`);
    }
    const name = decoder.decode(bytes.subarray(offset, offset + nameLen));
    offset += nameLen;
    const npyBytes = bytes.subarray(offset, offset + npyLen);
    offset += npyLen;
    if (entries.has(name)) throw new Error(`loadCheckpoint: duplicate parameter name "${name}" in checkpoint`);
    // Every entry was written by Tensor#toNpy, which emits the untyped '<V2'
    // descr only for bf16 (the ml_dtypes convention), so reading it as bf16
    // here is not a guess -- without it a bf16 checkpoint would save but
    // never load.
    entries.set(name, Tensor.fromNpy(npyBytes, { voidAs: "bf16" }));
  }
  const out: Record<string, Tensor> = Object.fromEntries(entries);
  if (version === 1) Object.defineProperty(out, LEGACY_LINEAR_LAYOUT, { value: true, enumerable: false });
  return out;
}
