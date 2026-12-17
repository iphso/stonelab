import { computeDispatchGrid, MAX_WORKGROUPS_PER_DIMENSION } from "./dispatch.js";

/** A buffer bound at one binding slot: either the whole buffer, or an explicit
 * `{ buffer, offset, size }` sub-range (e.g. one scalar slot of a shared scratch buffer). */
export type BindingResource = GPUBuffer | GPUBufferBinding;

/** Anything `PipelineCache.bind` can put at a binding slot: a buffer (or sub-range), a
 * texture view, or a sampler. */
export type KernelResource = BindingResource | GPUTextureView | GPUSampler;

/** A pipeline plus a bind group built once for a fixed set of buffers. Fixed-topology
 * solvers (Ember's stencil, a FLIP step with hundreds of CG dispatches per frame) re-run
 * the same kernel against the same buffers every step -- `dispatch` rebuilding a
 * GPUBindGroup per call is pure JS/driver overhead for them. */
export interface BoundKernel {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly label: string;
}

function toEntry(resource: KernelResource, binding: number): GPUBindGroupEntry {
  if ("buffer" in resource) return { binding, resource };
  // A GPUBuffer (the only one of the three that maps); texture views and samplers bind as is.
  if ("mapAsync" in resource) return { binding, resource: { buffer: resource } };
  return { binding, resource };
}

function checkGrid(label: string, gridX: number, gridY: number, gridZ: number): void {
  if (gridX > MAX_WORKGROUPS_PER_DIMENSION || gridY > MAX_WORKGROUPS_PER_DIMENSION || gridZ > MAX_WORKGROUPS_PER_DIMENSION) {
    throw new Error(
      `${label}: ${gridX}x${gridY}x${gridZ} workgroup grid exceeds the ` +
        `${MAX_WORKGROUPS_PER_DIMENSION}-per-dimension WebGPU dispatch limit.`,
    );
  }
}

function linearGrid(label: string, elementCount: number, workgroupSize: number): { x: number; y: number } {
  const totalWorkgroups = Math.max(1, Math.ceil(elementCount / workgroupSize));
  const grid = computeDispatchGrid(totalWorkgroups);
  if (!grid) {
    throw new Error(
      `${label}: ${totalWorkgroups} workgroups needed for ${elementCount} elements, ` +
        `exceeding even a ${MAX_WORKGROUPS_PER_DIMENSION}x${MAX_WORKGROUPS_PER_DIMENSION} 2D dispatch grid's capacity.`,
    );
  }
  return grid;
}

/** Formats a shader module's compilation messages as `label:line:col: error: text` lines. */
export async function compilationErrors(module: GPUShaderModule, label: string): Promise<string[]> {
  const info = await module.getCompilationInfo();
  return info.messages
    .filter((m) => m.type === "error")
    .map((m) => `${label}:${m.lineNum}:${m.linePos}: error: ${m.message}`);
}

/** Compiles WGSL compute pipelines and caches them by a caller-chosen key (so re-dispatching
 * the same shader on a later frame doesn't recompile it), and dispatches against them.
 * Every kernel must bind its buffers in the same order it declares them
 * (`@binding(0)`, `@binding(1)`, ...) -- `dispatch`/`dispatchLinear`/`bind` bind `buffers`
 * in the array order given, storage/uniform undistinguished (WGSL's binding declaration
 * already says which is which). */
export class PipelineCache {
  private readonly pipelines: Map<string, GPUComputePipeline>;

  /** `cache`, if given, is used (and mutated) as the underlying pipeline map instead of a
   * fresh one -- for a caller that already threads a shared `Map<string, GPUComputePipeline>`
   * through its own call sites and wants this class's dispatch helpers without changing
   * that map's ownership or type. */
  constructor(
    private readonly device: GPUDevice,
    cache?: Map<string, GPUComputePipeline>,
  ) {
    this.pipelines = cache ?? new Map();
  }

  getPipeline(key: string, code: string, entryPoint: string = "main"): GPUComputePipeline {
    let pipeline = this.pipelines.get(key);
    if (!pipeline) {
      const module = this.device.createShaderModule({ label: key, code });
      pipeline = this.device.createComputePipeline({ label: key, layout: "auto", compute: { module, entryPoint } });
      this.pipelines.set(key, pipeline);
    }
    return pipeline;
  }

  /** Like `getPipeline`, but surfaces WGSL compile errors as a thrown Error naming the
   * shader, line and column -- instead of the default behaviour, where a bad shader
   * yields an *invalid* pipeline plus an asynchronous uncapturederror, and every later
   * dispatch against it silently does nothing (Ember's `active`-is-a-reserved-word bug
   * presented exactly like that: the render simply never appeared). Use at startup. */
  async getPipelineChecked(key: string, code: string, entryPoint: string = "main"): Promise<GPUComputePipeline> {
    const cached = this.pipelines.get(key);
    if (cached) return cached;
    const module = this.device.createShaderModule({ label: key, code });
    const errors = await compilationErrors(module, key);
    if (errors.length > 0) throw new Error(`WGSL compilation failed:\n${errors.join("\n")}`);
    const pipeline = await this.device.createComputePipelineAsync({
      label: key,
      layout: "auto",
      compute: { module, entryPoint },
    });
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  /** Builds (once) the bind group for `pipeline` against `buffers` (texture views and
   * samplers too), for repeated `run`s. */
  bind(pipeline: GPUComputePipeline, buffers: readonly (KernelResource | null)[], label: string = "kernel"): BoundKernel {
    const bindGroup = this.device.createBindGroup({
      label,
      layout: pipeline.getBindGroupLayout(0),
      // null leaves a binding number unused (a kernel with one at a fixed high number).
      entries: buffers.flatMap((b, i) => (b === null ? [] : [toEntry(b, i)])),
    });
    return { pipeline, bindGroup, label };
  }

  /** Records a dispatch of a pre-bound kernel with an explicit workgroup grid. */
  run(pass: GPUComputePassEncoder, kernel: BoundKernel, gridX: number, gridY: number = 1, gridZ: number = 1): void {
    checkGrid(kernel.label, gridX, gridY, gridZ);
    pass.setPipeline(kernel.pipeline);
    pass.setBindGroup(0, kernel.bindGroup);
    pass.dispatchWorkgroups(Math.max(1, gridX), Math.max(1, gridY), Math.max(1, gridZ));
  }

  /** `run` for a one-invocation-per-element kernel folded linearly as
   * `gid.x + gid.y * (num_workgroups.x * workgroupSize)` -- see `dispatchLinear`. */
  runLinear(pass: GPUComputePassEncoder, kernel: BoundKernel, elementCount: number, workgroupSize: number): void {
    const grid = linearGrid(kernel.label, elementCount, workgroupSize);
    this.run(pass, kernel, grid.x, grid.y, 1);
  }

  /** Records one dispatch against `pass`, with `buffers` bound in order as a single bind
   * group (group 0). `gridX`/`gridY`/`gridZ` are workgroup *counts*, meaningful to the
   * shader directly (e.g. a tiled matmul reading `workgroup_id.xy` as an output tile
   * coordinate, or a 3D stencil reading `workgroup_id.xyz` as a grid cell block).
   * Builds a fresh bind group per call -- prefer `bind` + `run` for fixed buffer sets. */
  dispatch(
    pass: GPUComputePassEncoder,
    pipeline: GPUComputePipeline,
    buffers: readonly BindingResource[],
    gridX: number,
    gridY: number,
    gridZ: number = 1,
  ): void {
    checkGrid("PipelineCache.dispatch", gridX, gridY, gridZ);
    this.run(pass, this.bind(pipeline, buffers), gridX, gridY, gridZ);
  }

  /** Like `dispatch`, but for a kernel whose work is one invocation per output element,
   * folded linearly as `gid.x + gid.y * (num_workgroups.x * workgroupSize)` with an
   * `if (i >= n) { return; }` bounds check -- computes the (x, y) workgroup grid from
   * `elementCount` and the shader's own `@workgroup_size(workgroupSize)`, spreading across
   * a 2D grid if a single dimension's 65535-workgroup limit would be exceeded. */
  dispatchLinear(
    pass: GPUComputePassEncoder,
    pipeline: GPUComputePipeline,
    buffers: readonly BindingResource[],
    elementCount: number,
    workgroupSize: number,
  ): void {
    const grid = linearGrid("PipelineCache.dispatchLinear", elementCount, workgroupSize);
    this.dispatch(pass, pipeline, buffers, grid.x, grid.y, 1);
  }
}
