import {
  blockScanSource,
  BUCKETS_ITEM_WORKGROUP,
  createStorageBuffer,
  HASH_WGSL,
  INDIRECT_ARGS_BYTES,
  linearIndirectArgsSource,
  readBuffers,
  runIndirect,
  workgroupScanWgsl,
  type BindingResource,
  type BoundKernel,
  type PassSequence,
  type PipelineCache,
} from "webgpu-compute-kit";
import { SIM_PARAMS } from "./params.js";
import { PARTICLES_PER_CELL, type GridLayout } from "./scene.js";
import { g2pAdvectSource, prelude, SAMPLE_WGSL, WG, type ShaderConfig } from "./shaders.js";
import { withSeaDeparture } from "./sea.js";
import { CELL_MASS_UNITS } from "./narrowband-wgsl.js";

/**
 * Narrow-band FLIP (Ferstl, Ando, Wojtan, Westermann, Thuerey: "Narrow Band FLIP for Liquid
 * Simulations", CGF 2016), adapted to ST-FLIP's mass-based phase field.
 *
 * Particles are kept only within `band` cells (Chebyshev distance) of the air. Deeper liquid
 * -- the "interior" -- is carried by the grid alone, so the particle count grows with the
 * liquid's surface instead of its volume:
 *
 *   - `interior` (per cell, 0/1): deep liquid at the end of a step, from the step's own
 *     classification -- liquid with no air cell within `band` cells (three separable passes).
 *   - `virtualCells` (per cell, 0/1): that set advected (semi-Lagrangian, RK2) by the step's
 *     projected velocity to the particles' new time, thresholded at 1/2. Particles that
 *     drift deep into it (the cell and its six neighbours virtual) are absorbed by the cull
 *     pass: deleted, their mass added to their cell's virtual mass.
 *   - `virtualMass` (per cell, i32 in CELL_MASS_UNITS): the liquid the grid carries. The
 *     deposit pass gives every face the mass and momentum that much liquid deposits under
 *     P2G's kernel in expectation, so the phase field, classification and volume correction
 *     see the mass they would with particles. Its velocity is the previous step's projected
 *     field, advected semi-Lagrangian (the interior is pure semi-Lagrangian/PIC, as in the
 *     paper). It moves forward with the flow each step, split among the virtual cells where
 *     it lands, in integer units -- the total is conserved exactly (advectMassSource).
 *   - Release: a cell that is no longer deep (the surface came within `band` cells) turns
 *     its virtual mass back into particles -- whole ones, stratified and jittered, with the
 *     grid's pre-force velocity (G2P's FLIP update then hands them exactly the new
 *     velocity). A remainder of less than a particle stays on the grid until it merges with
 *     others.
 *
 *   Absorbing and releasing only convert mass between particles and the grid, so the narrow
 *   band conserves it. (The first version counted each virtual cell as exactly
 *   PARTICLES_PER_CELL particles; with more or fewer in it, every absorb and reseed changed
 *   the total -- the dam break gained 7% mid-collapse.)
 *
 * The particle count lives on the GPU (`counts`): deleted particles are marked dead
 * (position.x = -1, velocity 0 -- the particle tiles bucket them apart, and every particle
 * pass skips them) and compacted every COMPACT_EVERY steps; reseeded and spawned ones are
 * appended. Both with prefix sums (webgpu-compute-kit's scan.ts), which keep the particles'
 * order. Particle passes are dispatched indirectly from the count, which is also copied into
 * params.numParticles for their bounds checks.
 */

/** Slots of the `counts` buffer. */
export const NB_COUNT = { LIVE: 0, COMPACTED: 1, APPEND: 2, RESEED: 3, RESEED_BASE: 4, SIZE: 8 } as const;

/** Steps between compactions (deleted particles are marked dead in between). */
const COMPACT_EVERY = 4;

/** virtualMass fixed point (narrowband-wgsl.ts): units per cell of liquid at the seeded
 * density, and per particle (exact, so absorbing and releasing particles moves mass without
 * rounding). */
export { CELL_MASS_UNITS };
const PARTICLE_MASS_UNITS = CELL_MASS_UNITS / PARTICLES_PER_CELL;
if (!Number.isInteger(PARTICLE_MASS_UNITS)) throw new Error("PARTICLES_PER_CELL must divide CELL_MASS_UNITS");

/** Fraction of the normalized poly6 kernel (P2G's W_S along one axis, support [-1, 1] in face
 * units) that lies within [-1/2, 1/2]: the weight a cell centred on a face's row deposits
 * there, per axis. The two neighbours share the rest. */
function centralKernelWeight(): number {
  // integral of (35/32)(1 - r^2)^3 over [-1/2, 1/2], in closed form.
  const h = 0.5;
  const integral = h - h ** 3 + (3 / 5) * h ** 5 - h ** 7 / 7;
  return (35 / 32) * 2 * integral;
}

const CELL_FIELD_WGSL = /* wgsl */ `
// Trilinear sample of a cell-centred field at world position p (clamped to the grid).
fn sampleCells(p: vec3f) -> f32 {
  let d = vec3i(params.dims);
  let g = clamp(p * params.invDx - vec3f(0.5), vec3f(0.0), vec3f(d - vec3i(1)));
  let c0 = min(vec3i(floor(g)), max(d - vec3i(2), vec3i(0)));
  let t = g - vec3f(c0);
  var acc = 0.0;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    let w = mix(1.0 - t, t, vec3f(o));
    acc = acc + w.x * w.y * w.z * field[cellIndex(min(c0 + o, d - vec3i(1)))];
  }
  return acc;
}
`;

/** For kernels bound without the params uniform (bindings from 0). */
const PLAIN_HEADER = `const WG: u32 = ${WG}u;
fn linearId(gid: vec3u, nwg: vec3u) -> u32 { return gid.x + gid.y * nwg.x * WG; }`;

const LINEAR = `@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);`;

const SCAN_ENTRY = `@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let id = linearId(gid, nwg);
  let block = wid.x + wid.y * nwg.x;`;

/** Per particle, before P2G: particles deep in the virtual region are absorbed -- deleted,
 * their mass added to their cell's virtualMass. */
function cullSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read> virtualCells: array<u32>;
@group(0) @binding(4) var<storage, read_write> virtualMass: array<atomic<i32>>;
fn virtualAt(c: vec3i) -> bool { return (!cellInRange(c) && !outsideOpen(c)) || (cellInRange(c) && virtualCells[cellIndex(c)] != 0u); }
// Deep in the virtual region: the cell and its six neighbours (walls count) all are.
fn deepVirtual(c: vec3i) -> bool {
  if (!cellInRange(c) || virtualCells[cellIndex(c)] == 0u) { return false; }
  for (var n = 0u; n < 6u; n = n + 1u) {
    var o = vec3i(0);
    o[n / 2u] = select(-1, 1, (n & 1u) == 1u);
    if (!virtualAt(c + o)) { return false; }
  }
  return true;
}
${LINEAR}
  if (id >= params.numParticles) { return; }
  let p = positions[id].xyz;
  if (p.x < 0.0) { return; }
  let c = cellOf(p);
  if (deepVirtual(c)) {
    atomicAdd(&virtualMass[cellIndex(c)], ${PARTICLE_MASS_UNITS});
    positions[id] = vec4f(-1.0);
    velocities[id] = vec4f(0.0);
  }
}
`;
}

/** Per face: the virtual mass and its momentum, added to P2G's accumulators (before
 * normalize). Velocity: the previous step's projected field, RK2 back-traced over dtPrev. */
function depositSource(cfg: ShaderConfig): string {
  const wc = centralKernelWeight();
  const ws = (1 - wc) / 2;
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> virtualMass: array<i32>;
@group(0) @binding(2) var<storage, read> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read_write> accum: array<i32>;
${SAMPLE_WGSL}
fn kw(o: i32) -> f32 { return select(${ws.toFixed(8)}, ${wc.toFixed(8)}, o == 0); }
${LINEAR}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  let b = (axis + 1u) % 3u;
  let c = (axis + 2u) % 3u;
  var mass = 0.0;
  for (var s = -1; s <= 0; s = s + 1) {
    for (var ob = -1; ob <= 1; ob = ob + 1) {
      for (var oc = -1; oc <= 1; oc = oc + 1) {
        var cell = fc.xyz;
        cell[axis] = cell[axis] + s;
        cell[b] = cell[b] + ob;
        cell[c] = cell[c] + oc;
        if (!cellInRange(cell)) { continue; }
        let vm = virtualMass[cellIndex(cell)];
        if (vm <= 0) { continue; }
        mass = mass + 0.5 * kw(ob) * kw(oc) * f32(vm) * ${1 / CELL_MASS_UNITS};
      }
    }
  }
  if (mass <= 0.0) { return; }
  let m = mass * params.m0;
  var u = 0.0;
  if (!isSolidFace(axis, fc.xyz)) {
    var x = (vec3f(fc.xyz) + vec3f(0.5)) * params.dx;
    x[axis] = x[axis] - 0.5 * params.dx;
    let mid = clamp(x - 0.5 * params.dtPrev * sampleVelocity(x, 0u), vec3f(0.0), params.domain);
    let back = clamp(x - params.dtPrev * sampleVelocity(mid, 0u), vec3f(0.0), params.domain);
    u = sampleComponent(axis, back, 0u);
  }
  accum[id] = accum[id] + i32(round(m * ACCUM_SCALE));
  accum[params.numFaces + id] = accum[params.numFaces + id] + i32(round(clamp(m * u, -256.0, 256.0) * ACCUM_SCALE));
}
`;
}

/** Deep-liquid test, as three separable passes of a radius-`band` box: pass 0 marks cells
 * with an air cell within `band` along x (from cellType), pass 1 widens along y, pass 2 along
 * z and writes interior = liquid && no air nearby. */
function interiorSource(cfg: ShaderConfig, pass: 0 | 1 | 2, band: number): string {
  const input =
    pass === 0
      ? `@group(0) @binding(1) var<storage, read> cellType: array<u32>;
fn hit(c: vec3i) -> bool {
  // Air: open (non-solid) and not liquid. Outside the tank is wall, not air, except past an
  // open side.
  // (and a moving body's surroundings: particles there, so it never moves into grid-carried water)
  return outsideOpen(c) || (cellInRange(c) && ((!isSolidCell(c) && (cellType[cellIndex(c)] & 2u) == 0u) || nearBody(cellCenter(c))));
}`
      : `@group(0) @binding(1) var<storage, read> nearIn: array<u32>;
fn hit(c: vec3i) -> bool { return cellInRange(c) && nearIn[cellIndex(c)] != 0u; }`;
  const output =
    pass === 2
      ? `@group(0) @binding(2) var<storage, read> cellType: array<u32>;
@group(0) @binding(3) var<storage, read_write> interior: array<f32>;`
      : `@group(0) @binding(2) var<storage, read_write> nearOut: array<u32>;`;
  return `${prelude(cfg)}
${input}
${output}
${LINEAR}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  var near = false;
  for (var k = -${band}; k <= ${band}; k = k + 1) {
    var q = c;
    q[${pass}] = q[${pass}] + k;
    if (hit(q)) { near = true; break; }
  }
${
  pass === 2
    ? `  let liquid = (cellType[id] & 2u) != 0u;
  interior[id] = select(0.0, 1.0, liquid && !near);`
    : `  nearOut[id] = select(0u, 1u, near);`
}
}
`;
}

/** virtualCells = interior advected to the particles' new time (RK2 back-trace over dt
 * through the projected field), thresholded at 1/2. */
function advectSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read_write> virtualCells: array<u32>;
${SAMPLE_WGSL}
${CELL_FIELD_WGSL}
${LINEAR}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  if (isSolidCell(c)) {
    virtualCells[id] = 0u;
    return;
  }
  let x = cellCenter(c);
  let mid = clamp(x - 0.5 * params.dt * sampleVelocity(x, 0u), vec3f(0.0), params.domain);
  let back = clamp(x - params.dt * sampleVelocity(mid, 0u), vec3f(0.0), params.domain);
  virtualCells[id] = select(0u, 1u, sampleCells(back) >= 0.5);
}
`;
}

/** virtualMass carried to the particles' new time: each cell's mass moved forward (RK2 over
 * dt through the projected field) and split trilinearly among the virtual cells (the new
 * ones, from advectSource) around where it lands, into virtualMassNext -- or, if none are, all
 * of it into the nearest open cell. In integer units, the largest share taking the rounding,
 * so the total is conserved exactly. Mass outside the virtual region is release's remainder
 * (less than a particle): moving it whole lets remainders merge into whole particles instead
 * of spreading a dust of mass around the liquid. */
function advectMassSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> virtualMass: array<i32>;
@group(0) @binding(2) var<storage, read> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read_write> virtualMassNext: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read> virtualCells: array<u32>;
${SAMPLE_WGSL}
fn openCell(c: vec3i) -> bool { return cellInRange(c) && !isSolidCell(c); }
${LINEAR}
  if (id >= params.numCells) { return; }
  let total = virtualMass[id];
  if (total <= 0) { return; }
  // Mass that reached a drain leaves the tank, like the particles there (shaders.ts sceneSink).
  if (sceneSink(cellCenter(cellCoords(id)))) { return; }
  let x = cellCenter(cellCoords(id));
  let mid = clamp(x + 0.5 * params.dt * sampleVelocity(x, 0u), vec3f(0.0), params.domain);
  let to = clamp(x + params.dt * sampleVelocity(mid, 0u), vec3f(0.0), params.domain);
  let g = to * params.invDx - vec3f(0.5);
  let c0 = vec3i(floor(g));
  let t = g - vec3f(c0);
  var w: array<f32, 8>;
  var sum = 0.0;
  var best = 0u;
  var nearest = 0u;
  var nearestW = 0.0;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    let f = mix(1.0 - t, t, vec3f(o));
    let q = c0 + o;
    let wq = select(0.0, f.x * f.y * f.z, openCell(q));
    if (wq > nearestW) { nearest = n; nearestW = wq; }
    w[n] = select(0.0, wq, wq > 0.0 && virtualCells[cellIndex(q)] != 0u);
    sum = sum + w[n];
    if (w[n] > w[best]) { best = n; }
  }
  if (sum <= 0.0) {
    var to = id;
    if (nearestW > 0.0) {
      let o = vec3i(i32(nearest & 1u), i32((nearest >> 1u) & 1u), i32((nearest >> 2u) & 1u));
      to = cellIndex(c0 + o);
    }
    atomicAdd(&virtualMassNext[to], total);
    return;
  }
  var left = total;
  for (var n = 0u; n < 8u; n = n + 1u) {
    if (n == best || w[n] <= 0.0) { continue; }
    let share = min(i32(floor(f32(total) * (w[n] / sum))), left);
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    atomicAdd(&virtualMassNext[cellIndex(c0 + o)], share);
    left = left - share;
  }
  let o = vec3i(i32(best & 1u), i32((best >> 1u) & 1u), i32((best >> 2u) & 1u));
  atomicAdd(&virtualMassNext[cellIndex(c0 + o)], left);
}
`;
}

/** virtualMassNext becomes virtualMass, and is zeroed for the next advection. */
function commitMassSource(): string {
  return `${PLAIN_HEADER}
@group(0) @binding(0) var<storage, read_write> virtualMass: array<i32>;
@group(0) @binding(1) var<storage, read_write> virtualMassNext: array<i32>;
${LINEAR}
  if (id >= arrayLength(&virtualMass)) { return; }
  virtualMass[id] = virtualMassNext[id];
  virtualMassNext[id] = 0;
}
`;
}

/** Compaction, part 1: each workgroup's count of live particles, into blockSums (then
 * scanned by the kit's blockScanSource). */
function compactCountSource(): string {
  return `${PLAIN_HEADER}
@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> blockSums: array<u32>;
${workgroupScanWgsl(WG)}
${SCAN_ENTRY}
  var alive = 0u;
  if (id < counts[${NB_COUNT.LIVE}]) { alive = select(0u, 1u, positions[id].x >= 0.0); }
  let r = workgroupExclusiveScan(li, alive);
  if (li == 0u) { blockSums[block] = r.y; }
}
`;
}

/** Compaction, part 2: live particles written, in order, to the scratch buffers. */
function compactScatterSource(): string {
  return `${PLAIN_HEADER}
@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> scratchPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> scratchVel: array<vec4f>;
@group(0) @binding(4) var<storage, read> counts: array<u32>;
@group(0) @binding(5) var<storage, read> blockSums: array<u32>;
${workgroupScanWgsl(WG)}
${SCAN_ENTRY}
  var alive = 0u;
  var p = vec4f(0.0);
  if (id < counts[${NB_COUNT.LIVE}]) {
    p = positions[id];
    alive = select(0u, 1u, p.x >= 0.0);
  }
  let r = workgroupExclusiveScan(li, alive);
  if (alive != 0u) {
    let j = blockSums[block] + r.x;
    scratchPos[j] = p;
    scratchVel[j] = velocities[id];
  }
}
`;
}

/** Compaction, part 3 (over the old count): survivors copied back; the slots past them
 * marked dead with zero velocity (the max-speed reduction reads them). */
function copyBackSource(): string {
  return `${PLAIN_HEADER}
@group(0) @binding(0) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(2) var<storage, read> scratchPos: array<vec4f>;
@group(0) @binding(3) var<storage, read> scratchVel: array<vec4f>;
@group(0) @binding(4) var<storage, read> counts: array<u32>;
${LINEAR}
  if (id >= counts[${NB_COUNT.LIVE}]) { return; }
  if (id < counts[${NB_COUNT.COMPACTED}]) {
    positions[id] = scratchPos[id];
    velocities[id] = scratchVel[id];
  } else {
    positions[id] = vec4f(-1.0);
    velocities[id] = vec4f(0.0);
  }
}
`;
}

/** Compaction, part 4: the compacted count becomes the live count. */
const COMMIT_COMPACTION = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> counts: array<u32>;
@compute @workgroup_size(1)
fn main() { counts[${NB_COUNT.LIVE}] = counts[${NB_COUNT.COMPACTED}]; }
`;

/** Appends counts[APPEND] staged particles (the app's dropped water). */
function appendSource(capacity: number): string {
  return `${PLAIN_HEADER}
@group(0) @binding(0) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(2) var<storage, read> stagePos: array<vec4f>;
@group(0) @binding(3) var<storage, read> stageVel: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
${LINEAR}
  if (id >= atomicLoad(&counts[${NB_COUNT.APPEND}])) { return; }
  let j = atomicAdd(&counts[${NB_COUNT.LIVE}], 1u);
  if (j >= ${capacity}u) { return; }
  positions[j] = stagePos[id];
  velocities[j] = stageVel[id];
}
`;
}

/** Release: how many particles a cell's virtual mass turns back into -- all of it, in whole
 * particles, once the cell is no longer deep (less than a particle's worth stays on the
 * grid). Capped per step (the rest goes in later steps). */
const RELEASE_NEED_WGSL = /* wgsl */ `
const MAX_RELEASE = ${4 * PARTICLES_PER_CELL}u;
fn releaseNeed(id: u32) -> u32 {
  if (id >= params.numCells) { return 0u; }
  if (interior[id] != 0.0 || isSolidCell(cellCoords(id))) { return 0u; }
  return min(u32(max(virtualMass[id], 0) / ${PARTICLE_MASS_UNITS}), MAX_RELEASE);
}
`;

/** Release, part 1: each workgroup's (of cells) particle total, into cellBlockSums. */
function reseedCountSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> virtualMass: array<i32>;
@group(0) @binding(2) var<storage, read> interior: array<f32>;
@group(0) @binding(3) var<storage, read_write> blockSums: array<u32>;
${RELEASE_NEED_WGSL}
${workgroupScanWgsl(WG)}
${SCAN_ENTRY}
  let r = workgroupExclusiveScan(li, releaseNeed(id));
  if (li == 0u) { blockSums[block] = r.y; }
}
`;
}

/** Release, part 2: each cell's particles, appended after the live ones in cell order (up to
 * `capacity`), stratified-jittered with the pre-force grid velocity; the mass of those
 * written leaves virtualMass. */
function reseedScatterSource(cfg: ShaderConfig, capacity: number): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> virtualMass: array<i32>;
@group(0) @binding(2) var<storage, read> interior: array<f32>;
@group(0) @binding(3) var<storage, read> blockSums: array<u32>;
@group(0) @binding(4) var<storage, read> gridVel: array<f32>;
@group(0) @binding(5) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(7) var<storage, read> counts: array<u32>;
${SAMPLE_WGSL}
${HASH_WGSL}
${RELEASE_NEED_WGSL}
${workgroupScanWgsl(WG)}
${SCAN_ENTRY}
  let need = releaseNeed(id);
  let r = workgroupExclusiveScan(li, need);
  if (need == 0u) { return; }
  let base = counts[${NB_COUNT.LIVE}] + blockSums[block] + r.x;
  let written = min(need, ${capacity}u - min(base, ${capacity}u));
  virtualMass[id] = virtualMass[id] - i32(written) * ${PARTICLE_MASS_UNITS};
  let c = cellCoords(id);
  for (var s = 0u; s < written; s = s + 1u) {
    let j = base + s;
    let h = pcgHash(id * MAX_RELEASE + s + pcgHash(params.step ^ params.seed));
    let jitter = vec3f(rand01(h), rand01(h ^ 0x9e3779b9u), rand01(h ^ 0x7f4a7c15u));
    // Stratified: one particle per 2x2x2 subcell (repeating past 8), jittered within it.
    let sub = vec3f(f32(s & 1u), f32((s >> 1u) & 1u), f32((s >> 2u) & 1u));
    var p = (vec3f(c) + 0.5 * (sub + jitter)) * params.dx;
    // A cell partly in a solid: one landing in its solid part steps out to the surface.
    let d = sceneSdf(p);
    if (d < 0.0) { p = p + solidNormal(p) * (0.05 * params.dx - d); }
    positions[j] = vec4f(p, 0.0);
    velocities[j] = vec4f(sampleVelocity(p, params.numFaces), 0.0);
  }
}
`;
}

/** Seeding, part 1: every cell the scene starts liquid (`liquidWgsl`'s sceneLiquid at the
 * cell centre, outside solids) holds a full cell of virtual mass and is classified liquid,
 * for the interior passes. Release then turns the band's mass into particles (encodeSeed). */
function startLiquidSource(cfg: ShaderConfig, liquidWgsl: string): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> cellType: array<u32>;
@group(0) @binding(2) var<storage, read_write> virtualMass: array<i32>;
${liquidWgsl}
${LINEAR}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  let liquid = !isSolidCell(c) && sceneLiquid(cellCenter(c));
  cellType[id] = select(0u, 2u, liquid);
  virtualMass[id] = select(0, ${CELL_MASS_UNITS}, liquid);
}
`;
}

/** Seeding, part 2: the starting virtual region is the interior itself. */
function virtualFromInteriorSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> interior: array<f32>;
@group(0) @binding(2) var<storage, read_write> virtualCells: array<u32>;
${LINEAR}
  if (id >= params.numCells) { return; }
  virtualCells[id] = select(0u, 1u, interior[id] != 0.0);
}
`;
}

/** Release, part 3: the appended particles join the live count; RESEED_BASE marks where
 * they start (the reseeded-range G2P). */
const COMMIT_RESEED = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> counts: array<u32>;
@compute @workgroup_size(1)
fn main() {
  counts[${NB_COUNT.RESEED_BASE}] = counts[${NB_COUNT.LIVE}];
  counts[${NB_COUNT.LIVE}] = counts[${NB_COUNT.LIVE}] + counts[${NB_COUNT.RESEED}];
}
`;

/** The initial deep liquid, on the CPU, by the test the GPU's interior passes apply
 * (interiorSource): liquid with no air cell -- open, not liquid -- within `band` cells along
 * each axis (a box, out-of-range cells being wall). Seeding skips these cells and the band
 * starts them as grid-carried mass (NarrowBand.startDeep), so the particle count starts at
 * the band's instead of the whole liquid's. */
export function deepCells(grid: GridLayout, liquid: Uint8Array, solid: Uint8Array, band: number): Uint8Array {
  const { nx, ny, nz, numCells } = grid;
  let near = new Uint8Array(numCells);
  for (let c = 0; c < numCells; c++) near[c] = liquid[c] === 0 && solid[c] === 0 ? 1 : 0;
  // Widened along each axis in turn: a cell is near if a hit lies within `band` along the
  // line -- two sweeps per line (distance since the last hit, each way), linear in the cells.
  const lines: [number, number, number, number][] = [
    // [stride along the line, size, line count, start of line l]
    [1, nx, ny * nz, 0],
    [nx, ny, nx * nz, 1],
    [nx * ny, nz, nx * ny, 2],
  ];
  for (const [stride, size, count, axis] of lines) {
    const out = new Uint8Array(numCells);
    for (let l = 0; l < count; l++) {
      // First cell of line l: x lines are rows; y lines vary in (i, k); z lines in (i, j).
      const start = axis === 0 ? l * nx : axis === 1 ? (l % nx) + (l - (l % nx)) * ny : l;
      let since = band + 1;
      for (let q = 0, c = start; q < size; q++, c += stride) {
        since = near[c] ? 0 : since + 1;
        if (since <= band) out[c] = 1;
      }
      since = band + 1;
      for (let q = size - 1, c = start + (size - 1) * stride; q >= 0; q--, c -= stride) {
        since = near[c] ? 0 : since + 1;
        if (since <= band) out[c] = 1;
      }
    }
    near = out;
  }
  const deep = new Uint8Array(numCells);
  for (let c = 0; c < numCells; c++) deep[c] = liquid[c] === 1 && near[c] === 0 ? 1 : 0;
  return deep;
}

/** Byte offsets of the argument records in `args` (see linearIndirectArgsSource). */
const ARGS = { PARTICLES: 0, PARTICLES_BUCKETS: INDIRECT_ARGS_BYTES } as const;

/** One solver's narrow-band state and passes (see the top of this file). */
export class NarrowBand {
  readonly band: number;
  /** Interior advected to the particles' time: no particles there, mass on the grid. */
  readonly virtualCells: GPUBuffer;
  /** Indirect-dispatch records over the live particles: workgroups of WG at offset 0, of
   * BUCKETS_ITEM_WORKGROUP at `bucketArgsOffset`. */
  readonly args: GPUBuffer;
  readonly bucketArgsOffset = ARGS.PARTICLES_BUCKETS;
  readonly counts: GPUBuffer;
  readonly interior: GPUBuffer;
  /** Liquid the grid carries, per cell, in CELL_MASS_UNITS (i32): see the top of the file. */
  readonly virtualMass: GPUBuffer;
  private readonly virtualMassNext: GPUBuffer;
  private readonly reseedArgs: GPUBuffer;
  private readonly owned: GPUBuffer[];
  private readonly k: Record<
    "args" | "reseedArgs" | "cull" | "deposit" | "advect" | "advectMass" | "commitMass" | "compactCount" | "compactScan" | "compactScatter" | "copyBack" | "commitCompaction" | "append" | "reseedCount" | "reseedScan" | "reseedScatter" | "commitReseed" | "g2pReseeded",
    BoundKernel
  > & { interior: [BoundKernel, BoundKernel, BoundKernel] };
  /** Compaction and append scratch: ranges of the solver's transient buffer (TRANSIENT). */
  private readonly scratchPos: GPUBufferBinding;
  private readonly scratchVel: GPUBufferBinding;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: PipelineCache,
    private readonly cfg: ShaderConfig,
    private readonly grid: GridLayout,
    private readonly capacity: number,
    band: number,
    initialCount: number,
    private readonly io: {
      params: GPUBuffer;
      positions: GPUBuffer;
      velocities: GPUBuffer;
      gridVel: GPUBuffer;
      accum: GPUBuffer;
      cellType: GPUBuffer;
      scratchPos: GPUBufferBinding;
      scratchVel: GPUBufferBinding;
      /** The wakes' departure from the swell (sea.ts createSeaDeparture), for G2P's wave
       * generation; null: none. */
      seaDeparture?: GPUTextureView | null;
    },
  ) {
    this.band = band;
    const cells = grid.numCells;
    const buf = (bytes: number, label: string, usage = 0) => createStorageBuffer(device, bytes, usage, `nb ${label}`);
    this.counts = buf(NB_COUNT.SIZE * 4, "counts");
    this.args = buf(2 * INDIRECT_ARGS_BYTES, "particle args", GPUBufferUsage.INDIRECT);
    this.reseedArgs = buf(INDIRECT_ARGS_BYTES, "reseeded args", GPUBufferUsage.INDIRECT);
    this.interior = buf(cells * 4, "interior");
    this.virtualMass = buf(cells * 4, "virtual mass");
    this.virtualMassNext = buf(cells * 4, "virtual mass next");
    this.virtualCells = buf(cells * 4, "virtual cells");
    const near = [buf(cells * 4, "near 0"), buf(cells * 4, "near 1")] as const;
    this.scratchPos = io.scratchPos;
    this.scratchVel = io.scratchVel;
    const blockSums = buf(Math.ceil(capacity / WG) * 4, "particle block sums");
    const cellBlockSums = buf(Math.ceil(cells / WG) * 4, "cell block sums");
    this.owned = [this.counts, this.args, this.reseedArgs, this.interior, this.virtualMass, this.virtualMassNext, this.virtualCells, ...near, blockSums, cellBlockSums];
    device.queue.writeBuffer(this.counts, 0, new Uint32Array([initialCount, 0, 0, 0, 0, 0, 0, 0]));

    const { params, positions, velocities, gridVel, accum, cellType } = io;
    const { scratchPos, scratchVel, counts, interior, virtualMass, virtualMassNext, virtualCells } = this;
    const bind = (key: string, source: string, buffers: BindingResource[]) => pipelines.bind(pipelines.getPipeline(key, source), buffers, key);
    const sim = (key: string, source: string, buffers: BindingResource[]) => bind(key, source, [params, ...buffers]);
    this.k = {
      args: bind(
        `nb args ${capacity}`,
        linearIndirectArgsSource({ workgroupSizes: [WG, BUCKETS_ITEM_WORKGROUP], countIndex: NB_COUNT.LIVE, maxCount: capacity }),
        [counts, this.args],
      ),
      reseedArgs: bind(
        `nb reseeded args ${capacity}`,
        linearIndirectArgsSource({ workgroupSizes: [WG], countIndex: NB_COUNT.LIVE, offsetIndex: NB_COUNT.RESEED_BASE, maxCount: capacity }),
        [counts, this.reseedArgs],
      ),
      cull: sim("nb cull", cullSource(cfg), [positions, velocities, virtualCells, virtualMass]),
      deposit: sim("nb deposit", depositSource(cfg), [virtualMass, gridVel, accum]),
      interior: [
        sim(`nb interior x ${band}`, interiorSource(cfg, 0, band), [cellType, near[0]]),
        sim(`nb interior y ${band}`, interiorSource(cfg, 1, band), [near[0], near[1]]),
        sim(`nb interior z ${band}`, interiorSource(cfg, 2, band), [near[1], cellType, interior]),
      ],
      advect: sim("nb advect", advectSource(cfg), [interior, gridVel, virtualCells]),
      advectMass: sim("nb advect mass", advectMassSource(cfg), [virtualMass, gridVel, virtualMassNext, virtualCells]),
      commitMass: bind("nb commit mass", commitMassSource(), [virtualMass, virtualMassNext]),
      compactCount: bind("nb compact count", compactCountSource(), [positions, counts, blockSums]),
      compactScan: bind("nb compact scan", blockScanSource({ blockSize: WG, countIndex: NB_COUNT.LIVE, totalIndex: NB_COUNT.COMPACTED }), [blockSums, counts]),
      compactScatter: bind("nb compact scatter", compactScatterSource(), [positions, velocities, scratchPos, scratchVel, counts, blockSums]),
      copyBack: bind("nb copy back", copyBackSource(), [positions, velocities, scratchPos, scratchVel, counts]),
      commitCompaction: bind("nb commit compaction", COMMIT_COMPACTION, [counts]),
      append: bind(`nb append ${capacity}`, appendSource(capacity), [positions, velocities, scratchPos, scratchVel, counts]),
      reseedCount: sim("nb reseed count", reseedCountSource(cfg), [virtualMass, interior, cellBlockSums]),
      reseedScan: bind(`nb reseed scan ${cells}`, blockScanSource({ blockSize: WG, fixedCount: cells, totalIndex: NB_COUNT.RESEED }), [cellBlockSums, counts]),
      reseedScatter: sim(`nb reseed scatter ${capacity}`, reseedScatterSource(cfg, capacity), [virtualMass, interior, cellBlockSums, gridVel, positions, velocities, counts]),
      commitReseed: bind("nb commit reseed", COMMIT_RESEED, [counts]),
      g2pReseeded: pipelines.bind(
        pipelines.getPipeline("nb g2p reseeded", g2pAdvectSource(cfg, undefined, { firstSlot: NB_COUNT.RESEED_BASE })),
        withSeaDeparture([params, positions, velocities, gridVel, counts], io.seaDeparture ?? null),
        "nb g2p reseeded",
      ),
    };
  }

  /** Seeds on the GPU, the narrow band's start: every liquid cell as virtual mass
   * (`liquidWgsl`: the scene's sceneLiquid), the interior found by the step's own passes,
   * and the band's mass released as particles -- stratified, PARTICLES_PER_CELL to a cell,
   * with the grid's pre-force velocity (fill it first for a moving start). Passes over the
   * cells, so even a 60M-cell grid seeds in milliseconds; the count stays on the GPU
   * (readCount). */
  seed(liquidWgsl: string): void {
    const pc = this.pipelines;
    const { params, cellType } = this.io;
    const bind = (key: string, source: string, buffers: GPUBuffer[]) => pc.bind(pc.getPipeline(key, source), [params, ...buffers], key);
    const start = bind(`nb start liquid ${liquidWgsl}`, startLiquidSource(this.cfg, liquidWgsl), [cellType, this.virtualMass]);
    const virtual = bind("nb virtual from interior", virtualFromInteriorSource(this.cfg), [this.interior, this.virtualCells]);
    const cells = this.grid.numCells;
    const k = this.k;
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pc.runLinear(pass, start, cells, WG);
    for (const kernel of k.interior) pc.runLinear(pass, kernel, cells, WG);
    pc.runLinear(pass, k.reseedCount, cells, WG);
    pc.run(pass, k.reseedScan, 1);
    pc.runLinear(pass, k.reseedScatter, cells, WG);
    pc.run(pass, k.commitReseed, 1);
    pc.runLinear(pass, virtual, cells, WG);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Encoder commands before the step's first pass (none: kept for the solver's step). */
  clear(_encoder: GPUCommandEncoder): void {}

  /** Copies the live count into params.numParticles (the particle kernels' bound). Between
   * passes: ends the sequence's shared pass first. */
  private publishCount(encoder: GPUCommandEncoder, seq: PassSequence): void {
    seq.end();
    encoder.copyBufferToBuffer(this.counts, NB_COUNT.LIVE * 4, this.io.params, SIM_PARAMS.offsets.numParticles, 4);
  }

  /** After particles were added between steps (roam.ts): the particle dispatches sized, and
   * params.numParticles set, from the live count again -- the renderer's passes use both. */
  encodeRecount(encoder: GPUCommandEncoder): void {
    const pass = encoder.beginComputePass({ label: "nb recount" });
    this.pipelines.run(pass, this.k.args, 1);
    pass.end();
    encoder.copyBufferToBuffer(this.counts, NB_COUNT.LIVE * 4, this.io.params, SIM_PARAMS.offsets.numParticles, 4);
  }

  /** Before P2G: compact (every few steps), size the particle dispatches, cull. */
  encodeStart(encoder: GPUCommandEncoder, seq: PassSequence, stepCount: number): void {
    const pc = this.pipelines;
    const k = this.k;
    seq.section("nb cull", (pass) => {
      if (stepCount % COMPACT_EVERY === 0) {
        pc.run(pass, k.args, 1);
        runIndirect(pass, k.compactCount, this.args, ARGS.PARTICLES);
        pc.run(pass, k.compactScan, 1);
        runIndirect(pass, k.compactScatter, this.args, ARGS.PARTICLES);
        runIndirect(pass, k.copyBack, this.args, ARGS.PARTICLES);
        pc.run(pass, k.commitCompaction, 1);
      }
      pc.run(pass, k.args, 1);
    });
    this.publishCount(encoder, seq);
    seq.section("nb cull", (pass) => runIndirect(pass, k.cull, this.args, ARGS.PARTICLES));
  }

  /** After P2G: the virtual region's mass and momentum. */
  encodeDeposit(pass: GPUComputePassEncoder): void {
    this.pipelines.runLinear(pass, this.k.deposit, this.grid.numFaces, WG);
  }

  /** After the projection and extrapolation, before G2P: the new interior, reseeding where
   * the old virtual region is no longer deep, and the virtual region for the next step. */
  encodeBand(encoder: GPUCommandEncoder, seq: PassSequence): void {
    const pc = this.pipelines;
    const k = this.k;
    const cells = this.grid.numCells;
    seq.section("nb band", (pass) => {
      for (const kernel of k.interior) pc.runLinear(pass, kernel, cells, WG);
      pc.runLinear(pass, k.reseedCount, cells, WG);
      pc.run(pass, k.reseedScan, 1);
      pc.runLinear(pass, k.reseedScatter, cells, WG);
      pc.run(pass, k.commitReseed, 1);
      pc.runLinear(pass, k.advect, cells, WG);
      pc.runLinear(pass, k.advectMass, cells, WG);
      pc.runLinear(pass, k.commitMass, cells, WG);
      pc.run(pass, k.reseedArgs, 1);
    });
    this.publishCount(encoder, seq);
  }

  /** G2P for the particles reseeded this step (the tiled G2P only visits the step's
   * buckets, built before they existed). */
  encodeReseededG2P(pass: GPUComputePassEncoder): void {
    runIndirect(pass, this.k.g2pReseeded, this.reseedArgs);
  }

  /** Appends staged particles (dropped water) in their own submit; returns how many. */
  spawn(positions: Float32Array, velocities: Float32Array): number {
    const count = Math.min(positions.length / 4, this.capacity);
    if (count <= 0) return 0;
    const q = this.device.queue;
    q.writeBuffer(this.scratchPos.buffer, this.scratchPos.offset ?? 0, positions as unknown as Float32Array<ArrayBuffer>, 0, count * 4);
    q.writeBuffer(this.scratchVel.buffer, this.scratchVel.offset ?? 0, velocities as unknown as Float32Array<ArrayBuffer>, 0, count * 4);
    q.writeBuffer(this.counts, NB_COUNT.APPEND * 4, new Uint32Array([count]));
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.pipelines.runLinear(pass, this.k.append, count, WG);
    pass.end();
    q.submit([encoder.finish()]);
    return count;
  }

  /** The read of the GPU-side particle count, as u32 slot NB_COUNT.LIVE (for batching into
   * another read). */
  get countRead(): { buffer: GPUBuffer; byteLength: number } {
    return { buffer: this.counts, byteLength: NB_COUNT.SIZE * 4 };
  }

  /** The GPU-side particle count (live, plus dead ones not yet compacted). */
  async readCount(): Promise<number> {
    const [counts] = await readBuffers(this.device, [{ buffer: this.counts, byteLength: NB_COUNT.SIZE * 4 }], "u32");
    return counts![NB_COUNT.LIVE]!;
  }

  /** State that carries from one step to the next (for snapshots). */
  get stateBuffers(): GPUBuffer[] {
    return [this.counts, this.interior, this.virtualCells, this.virtualMass];
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
