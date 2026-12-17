import { createStorageBuffer, createUniformBuffer } from "./buffers.js";
import type { BindingResource } from "./pipeline.js";
import { uniformStruct } from "./uniforms.js";
import { defineKernel, kernelModule, kernelWgsl, type BoundSpecKernel, type Kernel, type KernelModule, type KernelSpec, type StorageBindingSpec } from "./kernel.js";

/**
 * Fixed-point accumulation: float values quantized to i32 at a declared scale, summed as
 * integers. Integer addition is associative and commutative, so a sum of quantized terms is
 * the same whatever order the GPU adds them in -- with native `atomicAdd`, in a tree, across
 * workgroups, on another vendor's GPU. A float sum is not: `atomicAddF32` (wgsl.ts) is exact
 * per add, but the result depends on the order the atomics happened to land in, which differs
 * run to run, and even a fixed-order float reduction differs between GPUs when the compiler
 * fuses a multiply-add. Tide's P2G moved to this (`ACCUM_SCALE`) and became both 3x faster
 * and bit-reproducible; this module promotes that into the kit.
 *
 * Conventions (a second implementation must match these exactly):
 *   - `toFixed(v) = i32(round(clamp(v, -clampAbs, clampAbs) * scale))`, with `round` half to
 *     even (WGSL's `round`; `roundHalfEven` here). The clamp keeps one wild value from wrapping
 *     a sum. With a power-of-two `scale` the multiply is exact in f32, so toFixed of a given f32
 *     is the same bits on every GPU; any other scale rounds the product (correctly rounded in
 *     both WGSL and JS, but not fusable with anything, so still deterministic in practice).
 *   - `fromFixed(q) = f32(q) * (1 / scale)` -- a float, for consumers that leave the integer
 *     domain; it is exact for power-of-two scales up to 2^24 in magnitude.
 *   - Sums wrap modulo 2^32 (on the GPU and in `fixedSumHost`): identical everywhere, but
 *     wrong. Keep |sum| < 2^31 / scale; `fixedCapacity` gives the term budget.
 */

/** Round half to even, as WGSL's `round` does (JS's Math.round rounds half up). */
export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}

/** The default clamp: the largest magnitude whose quantized value fits an i32. */
export function defaultClampAbs(scale: number): number {
  return Math.floor(2147483647 / scale);
}

/** A float as fixed point at `scale` (see the conventions above); mirrors the WGSL `toFixed`
 * in f32 arithmetic. */
export function toFixed(value: number, scale: number, clampAbs = defaultClampAbs(scale)): number {
  const v = Math.fround(Math.min(Math.max(Math.fround(value), -clampAbs), clampAbs));
  return roundHalfEven(Math.fround(v * scale)) | 0;
}

/** Fixed point back to a float (f32 arithmetic). */
export function fromFixed(q: number, scale: number): number {
  return Math.fround(Math.fround(q) * Math.fround(1 / scale));
}

/** Overflow guidance: how many terms of magnitude up to `maxAbsTerm` a fixed sum at `scale`
 * can take before |sum| can reach 2^31, and the resolution of one unit. */
export function fixedCapacity(scale: number, maxAbsTerm: number): { terms: number; resolution: number; maxAbsSum: number } {
  const maxAbsSum = 2147483647 / scale;
  return { terms: Math.floor(maxAbsSum / maxAbsTerm), resolution: 1 / scale, maxAbsSum };
}

export interface FixedPointOptions {
  /** Units per 1.0; a power of two (2^20 in Tide: 1e-6 resolution, |sum| < 2048). */
  scale: number;
  /** Magnitude clamp before quantizing (default: the largest that fits an i32). */
  clampAbs?: number;
}

function checkScale(scale: number): void {
  if (!(scale > 0) || !Number.isFinite(scale)) throw new Error(`fixed point: scale must be a positive finite number, got ${scale}.`);
}

/** WGSL declaring `FIXED_SCALE`, `fn toFixed(v: f32) -> i32` and `fn fromFixed(q: i32) -> f32`
 * for `options.scale`. Also as a module: `fixedPointModule`. */
export function fixedPointWgsl(options: FixedPointOptions): string {
  checkScale(options.scale);
  const clampAbs = options.clampAbs ?? defaultClampAbs(options.scale);
  return `
const FIXED_SCALE: f32 = ${f32Literal(options.scale)};
const FIXED_CLAMP: f32 = ${f32Literal(clampAbs)};
fn toFixed(v: f32) -> i32 { return i32(round(clamp(v, -FIXED_CLAMP, FIXED_CLAMP) * FIXED_SCALE)); }
fn fromFixed(q: i32) -> f32 { return f32(q) * ${f32Literal(Math.fround(1 / options.scale))}; }
`;
}

/** A float as an exact WGSL f32 literal. */
function f32Literal(v: number): string {
  const s = String(Math.fround(v));
  return /[.e]/i.test(s) ? s : `${s}.0`;
}

/** `fixedPointWgsl` as a kernel module (no bindings of its own). */
export function fixedPointModule(options: FixedPointOptions): KernelModule<{}> {
  return kernelModule({ label: `fixed point (scale ${options.scale})`, wgsl: fixedPointWgsl(options) });
}

/** A fixed-point atomic add into `buffer` (declared `array<atomic<i32>>`), quantizing with
 * `toFixed` (so the kernel needs `fixedPointWgsl`/`fixedPointModule` too): native integer
 * atomics, no compare-exchange retry, and an order-independent result. Zero-filling the
 * buffer gives 0.0; rebind it as `array<i32>` and `fromFixed` the entries to read them. */
export function atomicAddFixed(buffer: string, fnName: string = `${buffer}AddFixed`): string {
  return `
fn ${fnName}(index: u32, value: f32) {
  atomicAdd(&${buffer}[index], toFixed(value));
}
`;
}

// ---- Two-pass fixed-point sum ----

export const FIXED_SUM_WORKGROUP_SIZE = 256;
export const FIXED_SUM_MAX_PARTIALS = 256;

export interface FixedSumSpec extends FixedPointOptions {
  label: string;
  /** Read-only storage inputs, each `var<storage, read> <name>: array<type>`. */
  inputs: readonly { name: string; type: string }[];
  /** WGSL expression per element index `i` (u32): f32, quantized with `toFixed` before the
   * sum -- or, with `mapType: "i32"`, an i32 term summed as is (e.g. an accumulator buffer
   * that is already fixed point). */
  map: string;
  mapType?: "f32" | "i32";
  /** Extra WGSL (helpers) placed before the map function; no @bindings. */
  preamble?: string;
}

const PARAMS = uniformStruct([
  ["count", "u32"],
  ["numGroups", "u32"],
  ["outIndex", "u32"],
] as const);

const SCRATCH = `var<workgroup> scratch: array<i32, ${FIXED_SUM_WORKGROUP_SIZE}>;`;

const TREE_FOLD = `
scratch[lid.x] = acc;
workgroupBarrier();
for (var s = ${FIXED_SUM_WORKGROUP_SIZE / 2}u; s > 0u; s = s >> 1u) {
  if (lid.x < s) {
    scratch[lid.x] = scratch[lid.x] + scratch[lid.x + s];
  }
  workgroupBarrier();
}`;

/** The first pass: each workgroup sums (as i32) the quantized terms at positions i with
 * floor(i / 256) mod numGroups == wid.x, and writes one partial. */
export type FixedSumInputs = readonly { name: string; type: string }[];
export type FixedSumPartialBindings<I extends FixedSumInputs> = {
  params: { uniform: typeof PARAMS };
  partials: { storage: "array<i32>"; access: "read_write" };
} & { [K in I[number]["name"]]: StorageBindingSpec };

export function fixedSumPartialSpec<const I extends FixedSumInputs>(spec: FixedSumSpec & { inputs: I }): KernelSpec<FixedSumPartialBindings<I>, []> {
  const term = (spec.mapType ?? "f32") === "i32" ? "mapElement(i)" : "toFixed(mapElement(i))";
  return {
    label: `${spec.label}/partial`,
    workgroupSize: FIXED_SUM_WORKGROUP_SIZE,
    bindings: {
      params: { uniform: PARAMS },
      partials: { storage: "array<i32>", access: "read_write" },
      ...Object.fromEntries(spec.inputs.map((input) => [input.name, { storage: `array<${input.type}>` }])),
    } as FixedSumPartialBindings<I>,
    preamble: `${SCRATCH}
${fixedPointWgsl(spec)}
${spec.preamble ?? ""}
fn mapElement(i: u32) -> ${spec.mapType ?? "f32"} { return ${spec.map}; }`,
    body: `var acc = 0i;
let stride = ${FIXED_SUM_WORKGROUP_SIZE}u * params.numGroups;
for (var i = wid.x * ${FIXED_SUM_WORKGROUP_SIZE}u + lid.x; i < params.count; i = i + stride) {
  acc = acc + ${term};
}${TREE_FOLD}
if (lid.x == 0u) {
  partials[wid.x] = scratch[0];
}`,
  };
}

/** The second pass: one workgroup sums the partials into `out[outIndex]` (i32, fixed point). */
export const fixedSumFinishSpec = {
  label: "fixed-sum/finish",
  workgroupSize: FIXED_SUM_WORKGROUP_SIZE,
  bindings: {
    params: { uniform: PARAMS },
    partials: { storage: "array<i32>" },
    out: { storage: "array<i32>", access: "read_write" },
  },
  preamble: SCRATCH,
  body: `var acc = 0i;
for (var i = lid.x; i < params.numGroups; i = i + ${FIXED_SUM_WORKGROUP_SIZE}u) {
  acc = acc + partials[i];
}${TREE_FOLD}
if (lid.x == 0u) {
  out[params.outIndex] = scratch[0];
}`,
} as const satisfies KernelSpec;

export function fixedSumPartialSource(spec: FixedSumSpec): string {
  return kernelWgsl(fixedSumPartialSpec(spec));
}

export function fixedSumGroupCount(count: number): number {
  return Math.max(1, Math.min(FIXED_SUM_MAX_PARTIALS, Math.ceil(count / FIXED_SUM_WORKGROUP_SIZE)));
}

/** The CPU reference of a fixed sum over already-quantized i32 terms (wrapping). */
export function fixedSumHost(terms: ArrayLike<number>): number {
  let acc = 0;
  for (let i = 0; i < terms.length; i++) acc = (acc + terms[i]!) | 0;
  return acc;
}

/** The CPU reference of the first pass's partials (quantized terms in, one i32 per group). */
export function fixedSumPartialsHost(terms: ArrayLike<number>, count: number, numGroups: number): Int32Array {
  const partials = new Int32Array(numGroups);
  const stride = FIXED_SUM_WORKGROUP_SIZE * numGroups;
  for (let g = 0; g < numGroups; g++) {
    let acc = 0;
    for (let base = g * FIXED_SUM_WORKGROUP_SIZE; base < count; base += stride) {
      for (let i = base; i < Math.min(base + FIXED_SUM_WORKGROUP_SIZE, count); i++) acc = (acc + terms[i]!) | 0;
    }
    partials[g] = acc;
  }
  return partials;
}

export class BoundFixedSum {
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

  destroy(): void {
    for (const b of this.owned) b.destroy();
  }
}

/** A sum that is order-independent because it sums integers: `GpuReduction`'s shape (two
 * dispatches, result left in a storage buffer as an i32 at the spec's scale), with every term
 * quantized by `toFixed` first. Two GPUs that agree on the terms agree on the sum. */
export class GpuFixedSum {
  private readonly partial: Kernel<FixedSumPartialBindings<FixedSumInputs>>;
  private readonly finish: Kernel<typeof fixedSumFinishSpec.bindings>;

  constructor(
    private readonly device: GPUDevice,
    private readonly spec: FixedSumSpec,
  ) {
    this.partial = defineKernel(device, fixedSumPartialSpec(spec));
    this.finish = defineKernel(device, fixedSumFinishSpec);
  }

  check(): Promise<void> {
    return Promise.all([this.partial.check(), this.finish.check()]).then(() => {});
  }

  /** Binds `inputs` (in `spec.inputs` order) over elements `[0, count)`, writing the fixed-point
   * sum to i32 element `outIndex` of `output`. `numGroups` overrides the first-pass workgroup
   * count (tests of schedule independence); it must not change the result. */
  bind(inputs: readonly BindingResource[], count: number, output: GPUBuffer, outIndex = 0, numGroups = fixedSumGroupCount(count)): BoundFixedSum {
    if (inputs.length !== this.spec.inputs.length) throw new Error(`${this.spec.label}: expected ${this.spec.inputs.length} input(s), got ${inputs.length}`);
    if (numGroups < 1 || numGroups > FIXED_SUM_MAX_PARTIALS) throw new Error(`${this.spec.label}: numGroups ${numGroups} is not within 1..${FIXED_SUM_MAX_PARTIALS}.`);
    const params = createUniformBuffer(this.device, PARAMS.pack({ count, numGroups, outIndex }), `${this.spec.label}/params`);
    const partials = createStorageBuffer(this.device, FIXED_SUM_MAX_PARTIALS * 4, 0, `${this.spec.label}/partials`);
    const named = Object.fromEntries(this.spec.inputs.map((input, k) => [input.name, inputs[k]!]));
    const partialKernel = this.partial.bind({ params, partials, ...named }, `${this.spec.label}/partial`);
    const finishKernel = this.finish.bind({ params, partials, out: output }, `${this.spec.label}/finish`);
    return new BoundFixedSum(partialKernel, finishKernel, numGroups, [params, partials]);
  }
}
