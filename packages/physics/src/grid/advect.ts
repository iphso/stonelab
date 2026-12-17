// MacCormack advection (Selle et al. 2008, "An Unconditionally Stable MacCormack Method") of a
// MAC velocity and of a cell-centred vec4 field, as three compute passes each:
//   hat = A(q)          semi-Lagrangian, RK2 backtrace
//   til = A^R(hat)      the same step run backwards
//   out = hat + (q - til) / 2, clamped to the range of q around the backtrace (the limiter
//                        that keeps it unconditionally stable), written over til
// and a copy of out back into q. Everything is one compute pass's worth of dispatches, so it
// encodes between a solver's other kernels without breaking the pass.
import { createUniformBuffer, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { cellSamplerWgsl, faceSamplerWgsl, gridWgsl, type Grid } from "./grid.js";
import { activityWgsl } from "./activity.js";

const WG = 64;

/** Params: ambient = the vec4 value beyond the box (inflow through open sides); dtc = dt/dx
 * (m/s -> cells per step); limit = 1 for the MacCormack limiter, 0 for plain semi-Lagrangian;
 * ambientVel = the still air's velocity (wind) a settling block takes (activity, see below). */
const PARAMS_WGSL = /* wgsl */ `
struct AdvectParams { ambient: vec4f, dtc: f32, mode: f32, _a: f32, _b: f32, ambientVel: vec4f }
@group(0) @binding(0) var<uniform> params: AdvectParams;
@group(0) @binding(1) var<storage, read> vel: array<f32>;
`;

/** RK2 (midpoint) backtrace of p through `vel` over `dir * dtc`. */
const TRACE_WGSL = /* wgsl */ `
fn trace(p: vec3f, dir: f32) -> vec3f {
  let h = dir * params.dtc;
  let mid = p - 0.5 * h * velocityAt(p);
  return p - h * velocityAt(mid);
}
`;

function linearEntry(count: number, body: string): string {
  return /* wgsl */ `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  if (id >= ${count}u) { return; }
${body}
}`;
}

/** With activity (see activity.ts): the block's count gates the kernel -- 0 returns, 1 writes
 * the quiet value `settle` to `out` and returns. `binding` is the next free binding. */
function gate(grid: Grid, on: boolean, binding: number): { decl: string; cell: (out: string, settle: string) => string; face: (out: string, settle: string) => string } {
  if (!on) return { decl: "", cell: () => "", face: () => "" };
  return {
    decl: `@group(0) @binding(${binding}) var<storage, read> actv: array<u32>;
${activityWgsl(grid)}`,
    cell: (out, settle) => `  let act = cellActivity(cellCoords(id));
  if (act == 0u) { return; }
  if (act == 1u) { ${out} = ${settle}; return; }
`,
    face: (out, settle) => `  let fa = faceCoords(id);
  let act = faceActivity(u32(fa.w), fa.xyz);
  if (act == 0u) { return; }
  if (act == 1u) { ${out} = ${settle}; return; }
`,
  };
}

function cellStep(grid: Grid, dir: 1 | -1, harmonicX = false, closedFloor = false, activity = false): string {
  const g = gate(grid, activity, 4);
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(2) var<storage, read> src: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4f>;
${g.decl}
${faceSamplerWgsl("vel")}${cellSamplerWgsl("src", "sampleSrc", "params.ambient", harmonicX, closedFloor)}${TRACE_WGSL}
${linearEntry(grid.cells, `${g.cell("dst[id]", "params.ambient")}  let p = vec3f(cellCoords(id)) + 0.5;
  dst[id] = sampleSrc(trace(p, ${dir}.0));`)}`;
}

function cellCorrect(grid: Grid, harmonicX = false, closedFloor = false, activity = false): string {
  const g = gate(grid, activity, 5);
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(2) var<storage, read> q: array<vec4f>;
@group(0) @binding(3) var<storage, read> hat: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> til: array<vec4f>;
${g.decl}
${faceSamplerWgsl("vel")}${cellSamplerWgsl("q", "sampleQ", "params.ambient", harmonicX, closedFloor)}${TRACE_WGSL}
${linearEntry(grid.cells, `${g.cell("til[id]", "params.ambient")}  let h = hat[id];
  if (params.mode == 0.0) { til[id] = h; return; }
  let p = vec3f(cellCoords(id)) + 0.5;
  let r = sampleQRange(trace(p, 1.0));
  til[id] = clamp(h + 0.5 * (q[id] - til[id]), r[0], r[1]);`)}`;
}

function faceStep(grid: Grid, dir: 1 | -1, activity = false): string {
  const g = gate(grid, activity, 4);
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
${g.decl}
${faceSamplerWgsl("vel")}${faceSamplerWgsl("src", "s_")}${TRACE_WGSL}
${linearEntry(grid.faces, `${g.face("dst[id]", "params.ambientVel[u32(fa.w)]")}  let f = faceCoords(id);
  let axis = u32(f.w);
  dst[id] = s_faceComponent(axis, trace(facePos(axis, f.xyz), ${dir}.0));`)}`;
}

function faceCorrect(grid: Grid, activity = false): string {
  const g = gate(grid, activity, 4);
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(2) var<storage, read> hat: array<f32>;
@group(0) @binding(3) var<storage, read_write> til: array<f32>;
${g.decl}
${faceSamplerWgsl("vel")}${TRACE_WGSL}
${linearEntry(grid.faces, `${g.face("til[id]", "params.ambientVel[u32(fa.w)]")}  let h = hat[id];
  if (params.mode == 0.0) { til[id] = h; return; }
  let f = faceCoords(id);
  let axis = u32(f.w);
  let r = faceRange(axis, trace(facePos(axis, f.xyz), 1.0));
  til[id] = clamp(h + 0.5 * (vel[id] - til[id]), r.x, r.y);`)}`;
}

function copySource(count: number, type: string): string {
  return `@group(0) @binding(0) var<storage, read> src: array<${type}>;
@group(0) @binding(1) var<storage, read_write> dst: array<${type}>;
${linearEntry(count, "  dst[id] = src[id];")}`;
}

/** The copy back, gated by activity: settling blocks get the quiet state. */
function gatedCopySource(grid: Grid, faces: boolean): string {
  const g = gate(grid, true, 3);
  const type = faces ? "f32" : "vec4f";
  return `${gridWgsl(grid)}${PARAMS_WGSL.replace("@group(0) @binding(1) var<storage, read> vel: array<f32>;\n", "")}
@group(0) @binding(1) var<storage, read> src: array<${type}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${type}>;
${g.decl}
${linearEntry(faces ? grid.faces : grid.cells, `${faces ? g.face("dst[id]", "params.ambientVel[u32(fa.w)]") : g.cell("dst[id]", "params.ambient")}  dst[id] = src[id];`)}`;
}

export interface AdvectorOptions {
  /** Interpolate the scalars' x channel as 1/x (a gas temperature: see cellSamplerWgsl). */
  harmonicX?: boolean;
  /** The y = 0 side is a wall (the ground): no ambient inflow through it. */
  closedFloor?: boolean;
  /** Per-block activity counts (activity.ts): advect only active blocks, settle quiet ones. */
  activity?: GPUBuffer;
  /** Only scalars ride this advector (it never advects velocity): the face-sized scratch isn't
   * made (8 bytes a face: 24 a cell), and encodeVelocity throws. */
  scalarsOnly?: boolean;
}

export interface AdvectorBuffers {
  /** Packed MAC velocity (grid.faces f32). Advected in place by encodeVelocity. */
  velocity: GPUBuffer;
  /** Cell-centred vec4 field (grid.cells vec4f). Advected in place by encodeScalars. */
  scalars: GPUBuffer;
}

/** MacCormack advection of one solver's velocity and vec4 scalar field, with the scratch
 * buffers it needs. `scratch` exposes them for callers that want to reuse the memory between
 * advections (e.g. vorticity confinement's intermediate fields). */
export class Advector {
  readonly scratch: { cellA: GPUBuffer; cellB: GPUBuffer; faceA: GPUBuffer; faceB: GPUBuffer };
  private readonly velParams: GPUBuffer;
  private readonly scalarParams: GPUBuffer;
  private readonly k: { vel: BoundKernel[]; scalar: BoundKernel[] };
  private readonly scalarsOnly: boolean;
  private readonly paramData = new Float32Array(12);

  constructor(
    device: GPUDevice,
    private readonly pipelines: PipelineCache,
    private readonly grid: Grid,
    readonly buffers: AdvectorBuffers,
    options: AdvectorOptions = {},
  ) {
    const hx = options.harmonicX ?? false;
    const cf = options.closedFloor ?? false;
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const make = (bytes: number, label: string) => device.createBuffer({ size: bytes, usage: storage, label });
    this.scalarsOnly = options.scalarsOnly ?? false;
    const faceBytes = this.scalarsOnly ? 16 : grid.faces * 4;
    this.scratch = {
      cellA: make(grid.cells * 16, "advect cellA"),
      cellB: make(grid.cells * 16, "advect cellB"),
      faceA: make(faceBytes, "advect faceA"),
      faceB: make(faceBytes, "advect faceB"),
    };
    this.velParams = createUniformBuffer(device, new ArrayBuffer(48), "advect velocity params");
    this.scalarParams = createUniformBuffer(device, new ArrayBuffer(48), "advect scalar params");
    const { velocity: v, scalars: q } = buffers;
    const { cellA, cellB, faceA, faceB } = this.scratch;
    const bind = (key: string, code: string, res: GPUBuffer[]) => pipelines.bind(pipelines.getPipeline(key, code), res, key);
    const g = `${grid.dims.join("x")}`;
    const act = options.activity;
    if (!act) {
      this.k = {
        vel: this.scalarsOnly ? [] : [
          bind(`advect.face+.${g}`, faceStep(grid, 1), [this.velParams, v, v, faceA]),
          bind(`advect.face-.${g}`, faceStep(grid, -1), [this.velParams, v, faceA, faceB]),
          bind(`advect.faceC.${g}`, faceCorrect(grid), [this.velParams, v, faceA, faceB]),
          bind(`copy.f32.${grid.faces}`, copySource(grid.faces, "f32"), [faceB, v]),
        ],
        scalar: [
          bind(`advect.cell+.${g}.${hx}.${cf}`, cellStep(grid, 1, hx, cf), [this.scalarParams, v, q, cellA]),
          bind(`advect.cell-.${g}.${hx}.${cf}`, cellStep(grid, -1, hx, cf), [this.scalarParams, v, cellA, cellB]),
          bind(`advect.cellC.${g}.${hx}.${cf}`, cellCorrect(grid, hx, cf), [this.scalarParams, v, q, cellA, cellB]),
          bind(`copy.vec4.${grid.cells}`, copySource(grid.cells, "vec4f"), [cellB, q]),
        ],
      };
    } else {
      this.k = {
        vel: this.scalarsOnly ? [] : [
          bind(`advect.face+.${g}.act`, faceStep(grid, 1, true), [this.velParams, v, v, faceA, act]),
          bind(`advect.face-.${g}.act`, faceStep(grid, -1, true), [this.velParams, v, faceA, faceB, act]),
          bind(`advect.faceC.${g}.act`, faceCorrect(grid, true), [this.velParams, v, faceA, faceB, act]),
          bind(`copy.face.${g}.act`, gatedCopySource(grid, true), [this.velParams, faceB, v, act]),
        ],
        scalar: [
          bind(`advect.cell+.${g}.${hx}.${cf}.act`, cellStep(grid, 1, hx, cf, true), [this.scalarParams, v, q, cellA, act]),
          bind(`advect.cell-.${g}.${hx}.${cf}.act`, cellStep(grid, -1, hx, cf, true), [this.scalarParams, v, cellA, cellB, act]),
          bind(`advect.cellC.${g}.${hx}.${cf}.act`, cellCorrect(grid, hx, cf, true), [this.scalarParams, v, q, cellA, cellB, act]),
          bind(`copy.cell.${g}.act`, gatedCopySource(grid, false), [this.scalarParams, cellB, q, act]),
        ],
      };
    }
  }

  /** Writes this step's parameters (call before submitting the encoded passes). */
  setParams(queue: GPUQueue, dt: number, ambient: readonly [number, number, number, number], maccormack = true, ambientVelocity: readonly [number, number, number] = [0, 0, 0]): void {
    const d = this.paramData;
    d.set(ambient, 0);
    d[4] = dt / this.grid.dx;
    d[5] = maccormack ? 1 : 0;
    d.set(ambientVelocity, 8);
    queue.writeBuffer(this.velParams, 0, d);
    queue.writeBuffer(this.scalarParams, 0, d);
  }

  /** Velocity advects itself (reads and writes buffers.velocity). */
  encodeVelocity(pass: GPUComputePassEncoder): void {
    if (this.scalarsOnly) throw new Error("Advector: made with scalarsOnly, so it can't advect velocity");
    for (const k of this.k.vel) this.pipelines.runLinear(pass, k, this.grid.faces, WG);
  }

  /** The scalars ride the current velocity. */
  encodeScalars(pass: GPUComputePassEncoder): void {
    for (const k of this.k.scalar) this.pipelines.runLinear(pass, k, this.grid.cells, WG);
  }

  destroy(): void {
    for (const b of Object.values(this.scratch)) b.destroy();
    this.velParams.destroy();
    this.scalarParams.destroy();
  }
}

export const ADVECT_WORKGROUP = WG;
export { cellStep as advectCellSource, faceStep as advectFaceSource };
