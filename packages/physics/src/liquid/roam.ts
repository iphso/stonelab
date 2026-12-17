import { createUniformBuffer, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { CELL_MASS_UNITS, NB_COUNT } from "./narrowband.js";
import type { GridLayout } from "./scene.js";
import { prelude, WG, type ShaderConfig } from "./shaders.js";

/**
 * A tank that roams an endless sea (scene.sea.roam): the simulated water is a window onto the
 * open sea, and the window moves -- by whole cells, so the grid's state moves exactly with it.
 *
 * A shift by (sx, sz) cells moves the window sx cells along +x and sz along +z: everything
 * in it moves the other way in tank coordinates, and the solver's sea origin (FlipSolver
 * seaOrigin) moves on by as much, so in the world nothing has moved. What is shifted out of
 * the tank is dropped (particles marked dead, as the narrow band does).
 *
 * The strip of cells coming in (always inside the relaxation zone, sea.ts, which goes on
 * blending it into the open sea's waves) is made from two things:
 *
 * - Below the narrow band, the open sea itself (sea.ts seaSurfaceAt): full cells of the
 *   grid-carried water up to `band` cells under the waves' surface, none above. So the water
 *   coming in is the sea's, however far the tank goes. (Copying the deep water from the strip
 *   inside instead compounded: the cells against the tank's walls hold a little more of it,
 *   and the tank filled up, a few percent more every metre.)
 * - The band and the surface: a copy of the particles in the strip just inside, moved on by
 *   how much the waves differ between the two -- raised or lowered by the difference in their
 *   height, given the difference in their velocity -- and the grid's velocities likewise. So
 *   the new water continues the simulated water without a step, and carries the waves on; what
 *   is repeated is only the simulated water's small departure from them. (Filling the band
 *   from the waves too, in whole cells, left a step wherever the simulated water stood a
 *   centimetre off them, which ran inward as a ripple; copying without the waves' difference
 *   stretched the strip's ripples along the way the tank moved.)
 *
 * Derived state that each step rebuilds (cell types, face coefficients, the pressure's warm
 * start) is copied the same way, without the waves' difference.
 */

/** What a shifted buffer's incoming strip holds: a copy of the strip inside (velocity: moved
 * on by the waves' difference), or the open sea's deep water (interior and virtualCells: 1
 * where it lies deeper than the band; virtualMass: a full cell there). */
export type ShiftFill = "copy" | "velocity" | "interior" | "virtualCells" | "virtualMass";

function fillWgsl(fill: ShiftFill): string {
  switch (fill) {
    case "copy":
      return `return value;`;
    case "velocity":
      return `return bitcast<u32>(bitcast<f32>(value) + seaVelocityAt(facePosition(axis, dest))[axis] - seaVelocityAt(facePosition(axis, q))[axis]);`;
    case "interior":
      return `return bitcast<u32>(select(0.0, 1.0, deepSea(dest)));`;
    case "virtualCells":
      return `return select(0u, 1u, deepSea(dest));`;
    case "virtualMass":
      return `return bitcast<u32>(select(0, ${CELL_MASS_UNITS}, deepSea(dest)));`;
  }
}

/** WGSL shared by the shift passes (after the prelude): the shift and the open sea's deep water. */
function shiftCommon(band: number): string {
  return /* wgsl */ `
// The shift (cells, x and z).
@group(0) @binding(1) var<uniform> shift: vec4i;
// Whether cell c (of the old window: the params' sea origin is still its) lies deeper than the
// narrow band under the open sea's surface.
fn deepSea(c: vec3i) -> bool {
  let h = seaSurfaceAt((vec2f(f32(c.x), f32(c.z)) + vec2f(0.5)) * params.dx);
  return h - f32(c.y + 1) * params.dx > ${band}.0 * params.dx;
}`;
}

/** Grid buffers' values, shifted; the incoming strip as `fill` says. */
function gridShiftSource(cfg: ShaderConfig, band: number, layout: "cell" | "face", size: number, copies: number, fill: ShiftFill): string {
  return /* wgsl */ `
${prelude(cfg)}
${shiftCommon(band)}
@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

// Where index i (of n along an axis, shifted by s) takes its value from: i + s, or in the
// incoming strip i itself (new[i] = new[i - s] = old[i]: the strip inside, copied). walls: the
// first and last index are wall faces, kept.
fn shiftedIndex(i: i32, s: i32, n: i32, walls: bool) -> i32 {
  let lo = select(0, 1, walls);
  let hi = select(n - 1, n - 2, walls);
  if (s == 0 || i < lo || i > hi) { return i; }
  let j = i + s;
  if (j >= lo && j <= hi) { return j; }
  return i;
}
fn facePosition(axis: u32, c: vec3i) -> vec3f {
  var o = vec3f(0.5);
  o[axis] = 0.0;
  return (vec3f(c) + o) * params.dx;
}
// An incoming element: c of the new window, which in the old one lies at dest; its copy came from q.
fn incoming(axis: u32, dest: vec3i, q: vec3i, value: u32) -> u32 {
  ${fillWgsl(fill)}
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  if (id >= ${size * copies}u) { return; }
  let base = (id / ${size}u) * ${size}u;
  let local = id - base;
  ${
    layout === "cell"
      ? `let c = cellCoords(local);
  let d = vec3i(params.dims);
  let axis = 3u;`
      : `let fc = faceCoords(local);
  let axis = u32(fc.w);
  let c = fc.xyz;
  let d = faceDims(axis);`
  }
  // Faces on the tank's walls along their own axis stay as they are (their velocity is pinned
  // to zero), and are no source either: shifted in, that zero stopped the water one cell in
  // from the wall at every shift -- a line of dead water that the flow then broke up.
  var q = c;
  q.x = shiftedIndex(c.x, shift.x, d.x, axis == 0u);
  q.z = shiftedIndex(c.z, shift.y, d.z, axis == 2u);
  let value = src[base + ${layout === "cell" ? "u32(q.x + d.x * (q.y + d.y * q.z))" : "faceIndex(axis, q)"}];
  let dest = c + vec3i(shift.x, 0, shift.y);
  if (all(q == dest) || (axis == 0u && (c.x == 0 || c.x == d.x - 1)) || (axis == 2u && (c.z == 0 || c.z == d.z - 1))) {
    dst[id] = value;
  } else {
    dst[id] = incoming(axis, dest, q, value);
  }
}
`;
}

/** Particles, pass 1: the live count as it was, for pass 2 (which appends). */
const PARTICLE_COUNT_SOURCE = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> counts: array<u32>;
@compute @workgroup_size(1)
fn main() { counts[${NB_COUNT.SIZE - 1}] = counts[${NB_COUNT.LIVE}]; }
`;

/** Particles, pass 2: each live one moved with the window (dropped once outside it), and the
 * ones in the incoming strip -- along x, along z, or both -- copied where they were too, as
 * the strip's band (see the file comment). */
function particleShiftSource(cfg: ShaderConfig, band: number, capacity: number): string {
  return /* wgsl */ `
${prelude(cfg)}
${shiftCommon(band)}
@group(0) @binding(2) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;

// Whether old position x (along an axis of length size) lies in the strip a shift of s cells
// brings in: there, in the new window, it is copied to, the original having moved on.
fn copied(x: f32, s: i32, size: f32) -> bool {
  let w = f32(abs(s)) * params.dx;
  return (s > 0 && x >= size - w) || (s < 0 && x < w);
}
fn append(p: vec4f, v: vec4f) {
  let j = atomicAdd(&counts[${NB_COUNT.LIVE}], 1u);
  if (j < ${capacity}u) {
    positions[j] = p;
    velocities[j] = v;
  }
}
// A copy at p (new window) of the particle at old (old window): moved on by the waves'
// difference between them, in the old window's coordinates (the params' sea origin) -- unless
// it lands in the open sea's deep water, which the grid brings in.
fn appendCopy(p: vec3f, old: vec4f, v: vec4f) {
  let dest = p + vec3f(f32(shift.x), 0.0, f32(shift.y)) * params.dx;
  let rise = seaSurfaceAt(dest.xz) - seaSurfaceAt(old.xz);
  let y = p.y + rise;
  if (deepSea(vec3i(floor(vec3f(dest.x, y, dest.z) / params.dx)))) { return; }
  // Nor above the waves' surface (bar half a cell): the simulated water stands a little higher
  // than they do, and copied as it was, that water came in with every shift -- the tank filled.
  if (y > seaSurfaceAt(dest.xz) + 0.5 * params.dx) { return; }
  let gain = seaVelocityAt(vec3f(dest.x, y, dest.z)) - seaVelocityAt(old.xyz);
  append(vec4f(p.x, y, p.z, old.w), vec4f(v.xyz + gain, v.w));
}
fn inside(p: vec3f) -> bool { return p.x >= 0.0 && p.z >= 0.0 && p.x < params.domain.x && p.z < params.domain.z; }

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  if (id >= atomicLoad(&counts[${NB_COUNT.SIZE - 1}])) { return; }
  let old = positions[id];
  if (old.x < 0.0) { return; } // dead
  let v = velocities[id];
  let moved = vec3f(old.x - f32(shift.x) * params.dx, old.y, old.z - f32(shift.y) * params.dx);
  let copyX = copied(old.x, shift.x, params.domain.x);
  let copyZ = copied(old.z, shift.y, params.domain.z);
  if (copyX && moved.z >= 0.0 && moved.z < params.domain.z) { appendCopy(vec3f(old.x, old.y, moved.z), old, v); }
  if (copyZ && moved.x >= 0.0 && moved.x < params.domain.x) { appendCopy(vec3f(moved.x, old.y, old.z), old, v); }
  if (copyX && copyZ) { appendCopy(old.xyz, old, v); }
  if (inside(moved)) {
    positions[id] = vec4f(moved, old.w);
  } else {
    positions[id] = vec4f(-1.0);
    velocities[id] = vec4f(0.0);
  }
}
`;
}

/** White water (whitewater.ts: xyz, life; dead at life <= 0): moved, and gone outside. */
function whitewaterShiftSource(cfg: ShaderConfig, band: number, capacity: number): string {
  return /* wgsl */ `
${prelude(cfg)}
${shiftCommon(band)}
@group(0) @binding(2) var<storage, read_write> positions: array<vec4f>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  if (id >= ${capacity}u) { return; }
  var p = positions[id];
  if (p.w <= 0.0) { return; }
  p.x = p.x - f32(shift.x) * params.dx;
  p.z = p.z - f32(shift.y) * params.dx;
  if (p.x <= 0.0 || p.z <= 0.0 || p.x >= params.domain.x || p.z >= params.domain.z) { p.w = 0.0; }
  positions[id] = p;
}
`;
}

/** The window's shift passes for one solver. */
export class WindowShift {
  private readonly shift: GPUBuffer;
  private readonly grids: { kernel: BoundKernel; buffer: GPUBuffer; elements: number }[] = [];
  private readonly countKernel: BoundKernel;
  private readonly particleKernel: BoundKernel;
  private readonly whitewaterKernel: BoundKernel | null;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: PipelineCache,
    cfg: ShaderConfig,
    grid: GridLayout,
    /** The narrow band's width (cells). */
    band: number,
    private readonly io: {
      params: GPUBuffer;
      /** A buffer free between steps, as large as the largest shifted one: the copy shifted from. */
      scratch: GPUBuffer;
      positions: GPUBuffer;
      velocities: GPUBuffer;
      /** The narrow band's particle counts (NB_COUNT). */
      counts: GPUBuffer;
      capacity: number;
      whitewater: { positions: GPUBuffer; capacity: number } | null;
      /** Grid state: per cell or per face, `copies` arrays of it one after another. */
      shifted: { buffer: GPUBuffer; layout: "cell" | "face"; copies: number; fill: ShiftFill }[];
    },
  ) {
    const pc = pipelines;
    this.shift = createUniformBuffer(device, new ArrayBuffer(16), "window shift");
    for (const s of io.shifted) {
      const size = s.layout === "cell" ? grid.numCells : grid.numFaces;
      const elements = size * s.copies;
      if (elements * 4 > io.scratch.size) throw new Error(`window shift: scratch too small for ${s.buffer.label}`);
      const pipeline = pc.getPipeline(`window shift ${s.layout} x${s.copies} ${s.fill}`, gridShiftSource(cfg, band, s.layout, size, s.copies, s.fill));
      this.grids.push({ kernel: pc.bind(pipeline, [io.params, this.shift, { buffer: io.scratch, size: elements * 4 }, s.buffer], `shift ${s.buffer.label}`), buffer: s.buffer, elements });
    }
    this.countKernel = pc.bind(pc.getPipeline("window shift count", PARTICLE_COUNT_SOURCE), [io.counts], "shift count");
    this.particleKernel = pc.bind(pc.getPipeline("window shift particles", particleShiftSource(cfg, band, io.capacity)), [io.params, this.shift, io.positions, io.velocities, io.counts], "shift particles");
    this.whitewaterKernel = io.whitewater
      ? pc.bind(pc.getPipeline("window shift white water", whitewaterShiftSource(cfg, band, io.whitewater.capacity)), [io.params, this.shift, io.whitewater.positions], "shift white water")
      : null;
  }

  /** Records the shift by (sx, sz) cells. */
  encode(encoder: GPUCommandEncoder, sx: number, sz: number): void {
    this.device.queue.writeBuffer(this.shift, 0, new Int32Array([sx, sz, 0, 0]));
    const pc = this.pipelines;
    for (const g of this.grids) {
      encoder.copyBufferToBuffer(g.buffer, 0, this.io.scratch, 0, g.elements * 4);
      const pass = encoder.beginComputePass({ label: `shift ${g.buffer.label}` });
      pc.runLinear(pass, g.kernel, g.elements, WG);
      pass.end();
    }
    const pass = encoder.beginComputePass({ label: "shift particles" });
    pc.run(pass, this.countKernel, 1);
    pc.runLinear(pass, this.particleKernel, this.io.capacity, WG);
    if (this.whitewaterKernel) pc.runLinear(pass, this.whitewaterKernel, this.io.whitewater!.capacity, WG);
    pass.end();
  }

  destroy(): void {
    this.shift.destroy();
  }
}
