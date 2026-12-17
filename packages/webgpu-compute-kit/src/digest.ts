import { createStorageBuffer, createUniformBuffer, readBuffers } from "./buffers.js";
import type { BindingResource } from "./pipeline.js";
import { uniformStruct } from "./uniforms.js";
import { defineKernel, kernelModule, type BoundSpecKernel, type Kernel, type KernelSpec } from "./kernel.js";
import { HASH_WGSL } from "./wgsl.js";

/**
 * A deterministic 64-bit digest of a storage buffer, computed on the GPU, with a CPU
 * reference that must agree bit for bit.
 *
 * Why it exists: Loom shares GPU-generated chunks between peers on different GPUs and merges
 * them as a CRDT, which only works when every peer computes the same bits. Float shader math
 * can't promise that (two equivalent P2G kernels in Tide differed by a few units of 2^-20 on
 * one machine, from float-op fusion); integer math can. This digest is the integer-only
 * measurement: hash a buffer here, hash it on another machine, compare 16 hex characters.
 *
 * Definition (all arithmetic on u32, wrapping):
 *
 *   key(i)        = pcgHash(i * 0x9E3779B9 + 0x7F4A7C15)          a per-position key
 *   lo(i, w)      = pcgHash(w * (key(i) | 1) + key(i))            position-dependent odd multiplier
 *   hi(i, w)      = pcgHash((w ^ key(i)) * 0x85EBCA6B + i)
 *   word(i, w)    = hi(i, w) * 2^32 + lo(i, w)                    a 64-bit term
 *   digest(words) = ( sum_{i < n} word(i, words[i]) + word(0xFFFFFFFF - n, n) )  mod 2^64
 *
 * with pcgHash from `HASH_WGSL`. The combine is 64-bit addition: associative and commutative,
 * so no order of summation -- no workgroup schedule, no tree shape -- can change the result,
 * and the position key keeps swapped words from cancelling. The final term folds in the
 * length. The reduction is nevertheless a fixed-order two-pass tree (like `GpuReduction`, no
 * atomics), so the kernel's work is identical run to run as well.
 *
 * The digest is a checksum for equality testing between trusted peers, not a cryptographic
 * hash: an adversary who knows the function can craft collisions.
 */

export const DIGEST_WORKGROUP_SIZE = 256;
export const DIGEST_MAX_PARTIALS = 256;

/** A 64-bit digest as two u32 halves. */
export interface Digest {
  lo: number;
  hi: number;
}

/** WGSL of the per-word term, `fn digestWord(i: u32, w: u32) -> vec2u` (lo, hi), and the
 * 64-bit add `fn digestCombine(a: vec2u, b: vec2u) -> vec2u`. Needs pcgHash (HASH_WGSL). */
export const DIGEST_WGSL = `
fn digestKey(i: u32) -> u32 { return pcgHash(i * 0x9E3779B9u + 0x7F4A7C15u); }
fn digestWord(i: u32, w: u32) -> vec2u {
  let k = digestKey(i);
  let lo = pcgHash(w * (k | 1u) + k);
  let hi = pcgHash((w ^ k) * 0x85EBCA6Bu + i);
  return vec2u(lo, hi);
}
fn digestCombine(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x + b.x;
  let carry = select(0u, 1u, lo < a.x);
  return vec2u(lo, a.y + b.y + carry);
}
`;

/** `HASH_WGSL` + `DIGEST_WGSL` as a module, for kernels that want to hash in place. */
export const digestModule = kernelModule({ label: "digest", wgsl: `${HASH_WGSL}\n${DIGEST_WGSL}` });

// ---- CPU reference (the same functions on u32 arithmetic) ----

/** `HASH_WGSL`'s pcgHash, on the CPU. */
export function pcgHash(input: number): number {
  const state = (Math.imul(input >>> 0, 747796405) + 2891336453) >>> 0;
  const word = Math.imul((state >>> (((state >>> 28) + 4) & 31)) ^ state, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

function digestKey(i: number): number {
  return pcgHash((Math.imul(i >>> 0, 0x9e3779b9) + 0x7f4a7c15) >>> 0);
}

/** The 64-bit term of word `w` at position `i`. */
export function digestWord(i: number, w: number): Digest {
  const k = digestKey(i);
  const lo = pcgHash((Math.imul(w >>> 0, (k | 1) >>> 0) + k) >>> 0);
  const hi = pcgHash((Math.imul((w ^ k) >>> 0, 0x85ebca6b) + (i >>> 0)) >>> 0);
  return { lo, hi };
}

/** 64-bit wrapping addition of two digests. */
export function digestCombine(a: Digest, b: Digest): Digest {
  const lo = (a.lo + b.lo) >>> 0;
  const carry = lo < a.lo ? 1 : 0;
  return { lo, hi: (a.hi + b.hi + carry) >>> 0 };
}

/** The digest of `words` on the CPU: must equal the GPU's bit for bit. Any typed array over
 * a buffer may be passed; it is read as u32 words (a Float32Array's bit patterns, say). The
 * byte length must be a multiple of 4. */
export function digestHost(data: ArrayBufferView): Digest {
  if (data.byteLength % 4 !== 0) throw new Error(`digestHost: ${data.byteLength} bytes is not a whole number of u32 words.`);
  const words = new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4);
  let acc: Digest = { lo: 0, hi: 0 };
  for (let i = 0; i < words.length; i++) acc = digestCombine(acc, digestWord(i, words[i]!));
  return digestCombine(acc, digestWord((0xffffffff - words.length) >>> 0, words.length));
}

/** 16 lowercase hex characters, hi word first. */
export function digestHex(d: Digest): string {
  return d.hi.toString(16).padStart(8, "0") + d.lo.toString(16).padStart(8, "0");
}

export function digestEquals(a: Digest, b: Digest): boolean {
  return a.lo === b.lo && a.hi === b.hi;
}

// ---- GPU kernels ----

const PARAMS = uniformStruct([
  ["count", "u32"],
  ["numGroups", "u32"],
  ["outIndex", "u32"],
] as const);

const SCRATCH = `var<workgroup> scratch: array<vec2u, ${DIGEST_WORKGROUP_SIZE}>;`;

const TREE_FOLD = `
scratch[lid.x] = acc;
workgroupBarrier();
for (var s = ${DIGEST_WORKGROUP_SIZE / 2}u; s > 0u; s = s >> 1u) {
  if (lid.x < s) {
    scratch[lid.x] = digestCombine(scratch[lid.x], scratch[lid.x + s]);
  }
  workgroupBarrier();
}`;

/** The first pass: a grid-stride loop per thread over `data`'s words, then a workgroup tree
 * fold, writing one 64-bit partial per workgroup. Workgroup g sums the words at positions i
 * with floor(i / 256) mod numGroups == g. */
export const digestPartialSpec = {
  label: "digest/partial",
  workgroupSize: DIGEST_WORKGROUP_SIZE,
  uses: [digestModule],
  bindings: {
    params: { uniform: PARAMS },
    data: { storage: "array<u32>" },
    partials: { storage: "array<vec2u>", access: "read_write" },
  },
  preamble: SCRATCH,
  body: `var acc = vec2u(0u, 0u);
let stride = ${DIGEST_WORKGROUP_SIZE}u * params.numGroups;
for (var i = wid.x * ${DIGEST_WORKGROUP_SIZE}u + lid.x; i < params.count; i = i + stride) {
  acc = digestCombine(acc, digestWord(i, data[i]));
}${TREE_FOLD}
if (lid.x == 0u) {
  partials[wid.x] = scratch[0];
}`,
} as const satisfies KernelSpec;

/** The second pass: one workgroup folds the partials and the length term into
 * `out[2 * outIndex]` (lo) and `out[2 * outIndex + 1]` (hi). */
export const digestFinishSpec = {
  label: "digest/finish",
  workgroupSize: DIGEST_WORKGROUP_SIZE,
  uses: [digestModule],
  bindings: {
    params: { uniform: PARAMS },
    partials: { storage: "array<vec2u>" },
    out: { storage: "array<u32>", access: "read_write" },
  },
  preamble: SCRATCH,
  body: `var acc = vec2u(0u, 0u);
for (var i = lid.x; i < params.numGroups; i = i + ${DIGEST_WORKGROUP_SIZE}u) {
  acc = digestCombine(acc, partials[i]);
}${TREE_FOLD}
if (lid.x == 0u) {
  let d = digestCombine(scratch[0], digestWord(0xffffffffu - params.count, params.count));
  out[2u * params.outIndex] = d.x;
  out[2u * params.outIndex + 1u] = d.y;
}`,
} as const satisfies KernelSpec;

/** Number of first-pass workgroups for `count` words. */
export function digestGroupCount(count: number): number {
  return Math.max(1, Math.min(DIGEST_MAX_PARTIALS, Math.ceil(count / DIGEST_WORKGROUP_SIZE)));
}

/** CPU reference of the first pass's partials, for verifying it alone. */
export function digestPartialsHost(words: Uint32Array, count: number, numGroups: number): Uint32Array {
  const partials = new Uint32Array(2 * numGroups);
  for (let g = 0; g < numGroups; g++) {
    let acc: Digest = { lo: 0, hi: 0 };
    const stride = DIGEST_WORKGROUP_SIZE * numGroups;
    for (let base = g * DIGEST_WORKGROUP_SIZE; base < count; base += stride) {
      for (let i = base; i < Math.min(base + DIGEST_WORKGROUP_SIZE, count); i++) acc = digestCombine(acc, digestWord(i, words[i]!));
    }
    partials[2 * g] = acc.lo;
    partials[2 * g + 1] = acc.hi;
  }
  return partials;
}

/** One digest bound to a buffer and an output slot: exactly two dispatches. */
export class BoundDigest {
  constructor(
    private readonly partialKernel: BoundSpecKernel,
    private readonly finishKernel: BoundSpecKernel,
    readonly numGroups: number,
    private readonly owned: readonly GPUBuffer[] = [],
  ) {}

  encode(pass: GPUComputePassEncoder): void {
    this.partialKernel.run(pass, this.numGroups);
    this.finishKernel.run(pass, 1);
  }

  /** Frees the params and partials buffers `bind` created (not the data or output). */
  destroy(): void {
    for (const b of this.owned) b.destroy();
  }
}

/** The compiled digest (both passes), bindable to any buffer. The result lands in a storage
 * buffer, so a later kernel can compare it on the GPU, or `digestBuffer` reads it back. */
export class GpuDigest {
  private readonly partial: Kernel<typeof digestPartialSpec.bindings>;
  private readonly finish: Kernel<typeof digestFinishSpec.bindings>;

  constructor(private readonly device: GPUDevice) {
    this.partial = defineKernel(device, digestPartialSpec);
    this.finish = defineKernel(device, digestFinishSpec);
  }

  check(): Promise<void> {
    return Promise.all([this.partial.check(), this.finish.check()]).then(() => {});
  }

  /** Binds `data` (a STORAGE buffer or a sub-range of one) over its first `wordCount` u32
   * words, writing the digest to `out[2 * outIndex .. 2 * outIndex + 1]` (lo, hi). `out`
   * needs STORAGE usage and 8 * (outIndex + 1) bytes. `numGroups` overrides the first-pass
   * workgroup count (for tests of schedule independence); it must not change the result. */
  bind(data: BindingResource, wordCount: number, out: GPUBuffer, outIndex = 0, numGroups = digestGroupCount(wordCount)): BoundDigest {
    if (numGroups < 1 || numGroups > DIGEST_MAX_PARTIALS) throw new Error(`GpuDigest: numGroups ${numGroups} is not within 1..${DIGEST_MAX_PARTIALS}.`);
    const params = createUniformBuffer(this.device, PARAMS.pack({ count: wordCount, numGroups, outIndex }), "digest/params");
    const partials = createStorageBuffer(this.device, DIGEST_MAX_PARTIALS * 8, 0, "digest/partials");
    const partialKernel = this.partial.bind({ params, data, partials }, "digest/partial");
    const finishKernel = this.finish.bind({ params, partials, out }, "digest/finish");
    return new BoundDigest(partialKernel, finishKernel, numGroups, [params, partials]);
  }
}

/** Digests `buffer`'s first `wordCount` words (default: all of it) and reads the result
 * back. Convenience for tests and tools; a steady-state consumer keeps a `GpuDigest`. */
export async function digestBuffer(device: GPUDevice, buffer: GPUBuffer, wordCount = buffer.size / 4, digest = new GpuDigest(device)): Promise<Digest> {
  const out = createStorageBuffer(device, 8, GPUBufferUsage.COPY_SRC, "digest/out");
  const bound = digest.bind(buffer, wordCount, out);
  try {
    const encoder = device.createCommandEncoder({ label: "digest" });
    const pass = encoder.beginComputePass();
    bound.encode(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const [words] = await readBuffers(device, [{ buffer: out, byteLength: 8 }], "u32");
    return { lo: words![0]!, hi: words![1]! };
  } finally {
    bound.destroy();
    out.destroy();
  }
}
