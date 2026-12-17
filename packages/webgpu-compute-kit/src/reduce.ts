import type { BindingResource, PipelineCache } from "./pipeline.js";
import { createStorageBuffer, createUniformBuffer } from "./buffers.js";
import { uniformStruct } from "./uniforms.js";
import { defineKernel, kernelWgsl, type BindingSpecs, type BoundSpecKernel, type Kernel, type KernelSpec } from "./kernel.js";

/** Threads per workgroup, and the maximum number of first-pass workgroups. 256 is the
 * largest workgroup size every WebGPU device is guaranteed to support
 * (maxComputeInvocationsPerWorkgroup's default), and 256 partials is small enough for the
 * second pass to fold in a single workgroup. */
export const REDUCE_WORKGROUP_SIZE = 256;
export const REDUCE_MAX_PARTIALS = 256;

export type ReduceCombine = "sum" | "max" | "min";

export interface ReductionSpec {
  /** Used as the pipeline cache key prefix and in error messages. */
  label: string;
  /** Read-only storage inputs, bound in this order. `type` is the WGSL element type,
   * e.g. "f32" or "vec4f"; each becomes `var<storage, read> <name>: array<type>`. */
  inputs: readonly { name: string; type: string }[];
  /** WGSL expression of type f32, evaluated per element index `i` (a u32), e.g.
   * `"a[i] * b[i]"` for a dot product, `"length(vel[i].xyz)"` for a max speed. May call
   * functions defined in `preamble`. */
  map: string;
  combine: ReduceCombine;
  /** Extra WGSL (helper functions, constants) placed before the map function. Must not
   * declare any @binding. Input names, helper names and declarations are checked against
   * WGSL's reserved words. */
  preamble?: string;
}

const IDENTITY: Record<ReduceCombine, string> = {
  sum: "0.0",
  // Largest finite f32 magnitudes, as exact bit patterns. WGSL has no infinity literal, and
  // the "obvious" decimal 3.40282347e+38 is rejected by Chrome's parser ("cannot be
  // represented as f32" -- it rounds just past FLT_MAX), invalidating the whole pipeline.
  max: "bitcast<f32>(0xff7fffffu)",
  min: "bitcast<f32>(0x7f7fffffu)",
};

const COMBINE: Record<ReduceCombine, string> = {
  sum: "a + b",
  max: "max(a, b)",
  min: "min(a, b)",
};

const PARAMS = uniformStruct([
  ["count", "u32"],
  ["numGroups", "u32"],
  ["outIndex", "u32"],
] as const);

const SCRATCH = `var<workgroup> scratch: array<f32, ${REDUCE_WORKGROUP_SIZE}>;`;

function treeFold(): string {
  return `
scratch[lid.x] = acc;
workgroupBarrier();
for (var s = ${REDUCE_WORKGROUP_SIZE / 2}u; s > 0u; s = s >> 1u) {
  if (lid.x < s) {
    scratch[lid.x] = combine(scratch[lid.x], scratch[lid.x + s]);
  }
  // Barriers must be reached in uniform control flow, hence outside the if.
  workgroupBarrier();
}`;
}

/** The first pass: a grid-stride loop per thread, then a workgroup tree fold, writing one
 * partial per workgroup. Exported for tests and inspection. */
export function reducePartialSpec(spec: ReductionSpec): KernelSpec {
  return {
    label: `${spec.label}/partial`,
    workgroupSize: REDUCE_WORKGROUP_SIZE,
    bindings: {
      params: { uniform: PARAMS },
      partials: { storage: "array<f32>", access: "read_write" },
      ...Object.fromEntries(spec.inputs.map((input) => [input.name, { storage: `array<${input.type}>` }])),
    },
    preamble: `${SCRATCH}
fn combine(a: f32, b: f32) -> f32 { return ${COMBINE[spec.combine]}; }
${spec.preamble ?? ""}
fn mapElement(i: u32) -> f32 { return ${spec.map}; }`,
    body: `var acc = ${IDENTITY[spec.combine]};
let stride = ${REDUCE_WORKGROUP_SIZE}u * params.numGroups;
for (var i = wid.x * ${REDUCE_WORKGROUP_SIZE}u + lid.x; i < params.count; i = i + stride) {
  acc = combine(acc, mapElement(i));
}${treeFold()}
if (lid.x == 0u) {
  partials[wid.x] = scratch[0];
}`,
  };
}

/** The second pass: one workgroup folds every partial into `out[outIndex]`. */
export function reduceFinishSpec(combine: ReduceCombine): KernelSpec {
  return {
    label: `reduce-finish/${combine}`,
    workgroupSize: REDUCE_WORKGROUP_SIZE,
    bindings: {
      params: { uniform: PARAMS },
      partials: { storage: "array<f32>" },
      out: { storage: "array<f32>", access: "read_write" },
    },
    preamble: `${SCRATCH}
fn combine(a: f32, b: f32) -> f32 { return ${COMBINE[combine]}; }`,
    body: `var acc = ${IDENTITY[combine]};
for (var i = lid.x; i < params.numGroups; i = i + ${REDUCE_WORKGROUP_SIZE}u) {
  acc = combine(acc, partials[i]);
}${treeFold()}
if (lid.x == 0u) {
  out[params.outIndex] = scratch[0];
}`,
  };
}

/** WGSL of the first pass (see reducePartialSpec). */
export function reducePartialSource(spec: ReductionSpec): string {
  return kernelWgsl(reducePartialSpec(spec));
}

/** WGSL of the second pass (see reduceFinishSpec). */
export function reduceFinishSource(combine: ReduceCombine): string {
  return kernelWgsl(reduceFinishSpec(combine));
}

/** Number of first-pass workgroups for `count` elements. */
export function reduceGroupCount(count: number): number {
  return Math.max(1, Math.min(REDUCE_MAX_PARTIALS, Math.ceil(count / REDUCE_WORKGROUP_SIZE)));
}

/** One reduction bound to fixed inputs and a fixed output slot. Always exactly two
 * dispatches, whatever `count` is: the result lands in a storage buffer on the GPU, so a
 * dependent kernel (e.g. a CG step reading `alpha = rz / pAp`) can consume it in the same
 * command buffer with no CPU readback -- the thing that makes an iterative solver on the
 * GPU fast at all. */
export class BoundReduction {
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

  /** Frees the params and partials buffers `bind` created (not the inputs or output). */
  destroy(): void {
    for (const b of this.owned) b.destroy();
  }
}

/** A compiled reduction (both passes), bindable to any number of input/output sets. */
export class GpuReduction {
  private readonly partial: Kernel<BindingSpecs>;
  private readonly finish: Kernel<BindingSpecs>;

  /** `_pipelines` is unused (kernels cache their own pipelines per device); kept so existing
   * callers needn't change. */
  constructor(
    private readonly device: GPUDevice,
    _pipelines: PipelineCache | null,
    private readonly spec: ReductionSpec,
  ) {
    this.partial = defineKernel(device, reducePartialSpec(spec));
    this.finish = defineKernel(device, reduceFinishSpec(spec.combine));
  }

  /** Resolves once both passes compiled; rejects with the compiler's messages otherwise. */
  check(): Promise<void> {
    return Promise.all([this.partial.check(), this.finish.check()]).then(() => {});
  }

  /** Binds `inputs` (in `spec.inputs` order) over elements `[0, count)`, writing the
   * result as f32 to element `outIndex` of `output`. */
  bind(inputs: readonly BindingResource[], count: number, output: GPUBuffer, outIndex: number = 0): BoundReduction {
    if (inputs.length !== this.spec.inputs.length) {
      throw new Error(`${this.spec.label}: expected ${this.spec.inputs.length} input(s), got ${inputs.length}`);
    }
    const numGroups = reduceGroupCount(count);
    const params = createUniformBuffer(this.device, PARAMS.pack({ count, numGroups, outIndex }), `${this.spec.label}/params`);
    const partials = createStorageBuffer(this.device, REDUCE_MAX_PARTIALS * 4, 0, `${this.spec.label}/partials`);
    const named = Object.fromEntries(this.spec.inputs.map((input, k) => [input.name, inputs[k]!]));
    const partialKernel = this.partial.bind({ params, partials, ...named }, `${this.spec.label}/partial`);
    const finishKernel = this.finish.bind({ params, partials, out: output }, `${this.spec.label}/finish`);
    return new BoundReduction(partialKernel, finishKernel, numGroups, [params, partials]);
  }
}
