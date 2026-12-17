// An unbounded world, simulated through a window that follows the fire.
//
// The solver's grid is a dense box -- a window onto a world without edges. A WindowManager
// watches where the fire is (the solver's activity blocks), and when activity comes near the
// window's edge it moves and/or grows the window; when the fire has shrunk away from most of
// it, it shrinks. Inside the window, sparse simulation keeps quiet blocks free, so the window's
// cost follows the fire, and its memory follows the fire's bounding box (up to a budget).
//
// Moving the window: a new FireSim is built at the new origin and size --
// asynchronously, while the old one keeps running -- and the state is migrated on the GPU:
//   gas (velocity, temperature, species, oxygen, pressure) and the ground (puddles) are copied
//     where the windows overlap; outside, still ambient air (only quiet blocks ever leave)
//   solid fuel: the new window first lays the scene's fuel everywhere (as at a reset), then the
//     old window's fuel is copied over it where they overlap, and fuel blocks the window left
//     earlier are paged back in -- so burnt ground stays burnt and only ground the fire has
//     never reached is fresh
//   fuel leaving the window is paged out to the CPU (only blocks with fuel; the gas there is
//     ambient by construction)
//   activity carries over; every other block settles once
//   sparks and water parcels are translated into the new window's coordinates
// A window can also change its cell size (a fire that outgrew its budget gets cells twice the
// size, and so room twice as wide): then every field is averaged over the old cells each new
// one covers (fuel weighted by its mass), and the pages of fuel the window left are dropped --
// the surface map still remembers the burnt ground, so a host's ground fuel stays burnt.
import { ACTIVITY_BLOCK, activityDims } from "../grid/activity.js";
import type { FireSim } from "./sim.js";
import type { FireSolver } from "./solver.js";
import { oakFuel } from "./tree.js";
import { Nest } from "./nest.js";
import { computePipeline } from "../stack/pipelines.js";

type V3 = [number, number, number];
export interface WindowPlan {
  /** World corner (m): x and z a whole number of blocks; y the floor's height (the window's ground), kept. */
  origin: V3;
  dims: V3;
  /** Cell size (m), when it changes (a coarser window for a fire that outgrew its budget). */
  dx?: number;
  /** The footprint the window must hold (world x, z, m: the fire with its margin), when known. */
  must?: { lo: [number, number]; hi: [number, number] };
}

/** Blocks of fuel the window has left, by world block (bx,by,bz). */
export type FuelPages = Map<string, { fuel: Float32Array; fuelX: Float32Array }>;

const BLOCK_CELLS = ACTIVITY_BLOCK ** 3;
const WG = 64;

// Every kernel here takes its sizes and offsets from a uniform M, so each compiles once:
//   M.src, M.dst: grid dims (xyz); M.src.w: cells of src per cell of dst along each axis (r; 0 = 1)
//   M.off: dst -> src offset (xyz, src cells), count (w) | M.v: a vec4 value
// dst cell c covers src cells c * r + off .. + r - 1 (r = 1: the one at c + off).
const M_WGSL = /* wgsl */ `
struct Map { src: vec4i, dst: vec4i, off: vec4i, v: vec4f }
@group(0) @binding(0) var<uniform> M: Map;
fn dcoords(id: u32) -> vec3i { let d = M.dst.xyz; return vec3i(i32(id) % d.x, (i32(id) / d.x) % d.y, i32(id) / (d.x * d.y)); }
fn sindex(s: vec3i) -> i32 { let d = M.src.xyz; if (any(s < vec3i(0)) || any(s >= d)) { return -1; } return s.x + d.x * (s.y + d.y * s.z); }
fn ratio() -> i32 { return max(M.src.w, 1); }
`;

function entry(body: string): string {
  return `@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  if (id >= u32(M.off.w)) { return; }
${body}
}`;
}

/** A per-cell (column) field: dst cell c takes the mean of the src cells it covers that exist,
 * else the fallback (M.v for "value", or the cell's own value for "keep"). */
function remapSource(type: "vec4f" | "vec2f" | "f32", fallback: "value" | "keep"): string {
  const v = type === "vec4f" ? "M.v" : type === "vec2f" ? "M.v.xy" : "M.v.x";
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read> src: array<${type}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${type}>;
${entry(`  let r = ratio();
  let c = dcoords(id) * r + M.off.xyz;
  var acc = ${type}();
  var n = 0;
  for (var k = 0; k < r; k++) { for (var j = 0; j < r; j++) { for (var i = 0; i < r; i++) {
    let si = sindex(c + vec3i(i, j, k));
    if (si >= 0) { acc += src[u32(si)]; n++; }
  } } }
  if (n > 0) { dst[id] = acc / f32(n); }${fallback === "value" ? ` else { dst[id] = ${v}; }` : ""}`)}`;
}

/** Solid fuel (fuel and fuelX together): dst cell c takes the src cells it covers -- densities and
 * water averaged, temperatures and diameter weighted by the fuel's mass, the kind of the cell with
 * the most -- where any exist; else it keeps its own (freshly laid). */
function remapFuelSource(): string {
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read> fuelA: array<vec4f>;
@group(0) @binding(2) var<storage, read> fuelXA: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> fuelB: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> fuelXB: array<vec4f>;
${entry(`  let r = ratio();
  let c = dcoords(id) * r + M.off.xyz;
  var sum = vec4f(0.0);
  var n = 0;
  var wsum = 0.0;
  var t = 0.0;
  var core = 0.0;
  var diam = 0.0;
  var hottest = 0.0;
  var kind = 0.0;
  var most = -1.0;
  for (var k = 0; k < r; k++) { for (var j = 0; j < r; j++) { for (var i = 0; i < r; i++) {
    let si = sindex(c + vec3i(i, j, k));
    if (si < 0) { continue; }
    let f = fuelA[u32(si)];
    let x = fuelXA[u32(si)];
    sum += f;
    n++;
    let w = max(f.x, 1e-6);
    wsum += w;
    t += w * f.y;
    core += w * x.x;
    diam += w * x.w;
    hottest = max(hottest, x.z);
    if (f.x > most) { most = f.x; kind = x.y; }
  } } }
  if (n == 0) { return; }
  if (r == 1) { let si = u32(sindex(c)); fuelB[id] = fuelA[si]; fuelXB[id] = fuelXA[si]; return; }
  let m = sum / f32(n);
  fuelB[id] = vec4f(m.x, t / wsum, m.z, m.w);
  fuelXB[id] = vec4f(core / wsum, kind, hottest, diam / wsum);`)}`;
}

/** MAC face velocities (packed u, v, w): the mean of the src faces a dst face covers (r x r on its
 * plane); outside, the still air's velocity (M.v). */
function remapFacesSource(keep = false): string {
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
fn fdims(d: vec3i, a: u32) -> vec3i { var e = d; e[a] = e[a] + 1; return e; }
fn fcount(d: vec3i, a: u32) -> u32 { let e = fdims(d, a); return u32(e.x * e.y * e.z); }
${entry(`  let d = M.dst.xyz;
  let s = M.src.xyz;
  var a = 0u;
  var base = 0u;
  if (id >= fcount(d, 0u) + fcount(d, 1u)) { a = 2u; base = fcount(d, 0u) + fcount(d, 1u); } else if (id >= fcount(d, 0u)) { a = 1u; base = fcount(d, 0u); }
  let dd = fdims(d, a);
  let l = i32(id - base);
  let r = ratio();
  let f0 = vec3i(l % dd.x, (l / dd.x) % dd.y, l / (dd.x * dd.y)) * r + M.off.xyz;
  let sd = fdims(s, a);
  var sbase = 0u;
  if (a >= 1u) { sbase = fcount(s, 0u); }
  if (a == 2u) { sbase = sbase + fcount(s, 1u); }
  var e = vec3i(r);
  e[a] = 1;
  var acc = 0.0;
  var n = 0;
  for (var k = 0; k < e.z; k++) { for (var j = 0; j < e.y; j++) { for (var i = 0; i < e.x; i++) {
    let f = f0 + vec3i(i, j, k);
    if (all(f >= vec3i(0)) && all(f < sd)) { acc += src[sbase + u32(f.x + sd.x * (f.y + sd.y * f.z))]; n++; }
  } } }
  if (n > 0) { dst[id] = acc / f32(n); }${keep ? "" : " else { dst[id] = M.v[a]; }"}`)}`;
}

/** Activity: carried where the windows overlap (the most of the blocks a block covers); everything
 * else settles once (1). */
function remapActivitySource(keep = false): string {
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
${entry(`  let r = ratio();
  let c = dcoords(id) * r + M.off.xyz;
  var a = ${keep ? "dst[id]" : "1u"};
  for (var k = 0; k < r; k++) { for (var j = 0; j < r; j++) { for (var i = 0; i < r; i++) {
    let si = sindex(c + vec3i(i, j, k));
    if (si >= 0) { a = max(a, src[u32(si)]); }
  } } }
  dst[id] = max(a, 1u);`)}`;
}

/** Fuel blocks in or out: block list[i] of a grid (M.src) <-> slot i of a staging buffer. */
function pageSource(out: boolean): string {
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read> list: array<u32>;
@group(0) @binding(2) var<storage, ${out ? "read" : "read_write"}> fuel: array<vec4f>;
@group(0) @binding(3) var<storage, ${out ? "read" : "read_write"}> fuelX: array<vec4f>;
@group(0) @binding(4) var<storage, ${out ? "read_write" : "read"}> stage: array<vec4f>;
${entry(`  let slot = id / ${BLOCK_CELLS}u;
  let l = id % ${BLOCK_CELLS}u;
  let D = vec3u(M.src.xyz);
  let BD = D / ${ACTIVITY_BLOCK}u;
  let b = list[slot];
  let bc = vec3u(b % BD.x, (b / BD.x) % BD.y, b / (BD.x * BD.y));
  let c = bc * ${ACTIVITY_BLOCK}u + vec3u(l % ${ACTIVITY_BLOCK}u, (l / ${ACTIVITY_BLOCK}u) % ${ACTIVITY_BLOCK}u, l / ${ACTIVITY_BLOCK * ACTIVITY_BLOCK}u);
  let i = c.x + D.x * (c.y + D.y * c.z);
  ${out ? "stage[2u * id] = fuel[i];\n  stage[2u * id + 1u] = fuelX[i];" : "fuel[i] = stage[2u * id];\n  fuelX[i] = stage[2u * id + 1u];"}`)}`;
}

/** Compiles the page kernels (a stand-in's move reads back no fuel, so pages nothing out: FireWorld.warm). */
export function warmPages(device: GPUDevice): void {
  computePipeline(device, pageSource(true), "window page out");
  computePipeline(device, pageSource(false), "window page in");
}

/** Per block of a grid (M.src): does it hold any fuel (laid density > 0)? */
function hasFuelSource(): string {
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read> fuel: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> has: array<u32>;
${entry(`  let D = vec3u(M.src.xyz);
  let BD = D / ${ACTIVITY_BLOCK}u;
  let bc = vec3u(id % BD.x, (id / BD.x) % BD.y, id / (BD.x * BD.y)) * ${ACTIVITY_BLOCK}u;
  var any = 0u;
  for (var l = 0u; l < ${BLOCK_CELLS}u && any == 0u; l = l + 1u) {
    let c = bc + vec3u(l % ${ACTIVITY_BLOCK}u, (l / ${ACTIVITY_BLOCK}u) % ${ACTIVITY_BLOCK}u, l / ${ACTIVITY_BLOCK * ACTIVITY_BLOCK}u);
    if (fuel[c.x + D.x * (c.y + D.y * c.z)].w > 0.0) { any = 1u; }
  }
  has[id] = any;`)}`;
}

/** Moves particle positions (vec4 stride M.src.x, xyz at the first vec4) by M.v.xyz, then scales them by M.dst.w (0 = 1). */
function translateSource(): string {
  return `${M_WGSL}
@group(0) @binding(1) var<storage, read_write> parts: array<vec4f>;
${entry(`  let i = u32(M.src.x) * id;
  let s = select(1.0, bitcast<f32>(M.dst.w), M.dst.w != 0);
  parts[i] = vec4f((parts[i].xyz + M.v.xyz) * s, parts[i].w);`)}`;
}

interface MapArgs { src: V3; dst: V3; off: V3; count: number; v?: [number, number, number, number]; r?: number; scale?: number }
function run(device: GPUDevice, code: string, m: MapArgs, buffers: GPUBuffer[], label: string, enc: GPUCommandEncoder): void {
  // (the shared store: FireWorld.warm compiles these too, running a move on a stand-in device)
  const pipeline = computePipeline(device, code, label);
  const ub = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `${label} map` });
  const data = new ArrayBuffer(64);
  new Int32Array(data, 0, 12).set([...m.src, m.r ?? 1, ...m.dst, 0, ...m.off, m.count]);
  if (m.scale !== undefined) new Float32Array(data, 28, 1)[0] = m.scale;
  new Float32Array(data, 48, 4).set(m.v ?? [0, 0, 0, 0]);
  device.queue.writeBuffer(ub, 0, data);
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [ub, ...buffers].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const pass = enc.beginComputePass({ label });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  const groups = Math.ceil(m.count / WG);
  pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
  pass.end();
  garbage.push(ub);
}
/** Uniforms of encoded-but-maybe-unsubmitted work: destroyed once migrate's work is done. */
const garbage: GPUBuffer[] = [];

async function readU32(device: GPUDevice, buf: GPUBuffer, bytes = buf.size): Promise<Uint32Array> {
  const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, rb, 0, bytes);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(rb.getMappedRange().slice(0));
  rb.unmap();
  rb.destroy();
  return out;
}

const blockKey = (b: V3) => `${b[0]},${b[1]},${b[2]}`;

/** Moves everything from `from` into `to` (built at the new window). See the file comment. */
export async function migrate(device: GPUDevice, from: FireSim, to: FireSim, pages: FuelPages): Promise<void> {
  const a = from.solver, b = to.solver, dx = a.grid.dx;
  const ab = ACTIVITY_BLOCK;
  const T: [string, number][] = [["start", performance.now()]];
  // fuel still on its way down in a (deposits land a few a step) lands now: a's cells are copied
  // over b's freshly laid scene below, and fuel not yet landed in a would be copied as none -- a
  // window that moved in its first second lost the scene's logs and coals, and the fire went out
  a.flushFuel();
  const mark = (n: string) => T.push([n, performance.now()]);
  // cells of a per cell of b along each axis (1, or 2 for a window that coarsened)
  const r = Math.max(1, Math.round(b.grid.dx / dx));
  // a's cells from a's corner to b's (a whole number of blocks)
  const offCells = [0, 1, 2].map((i) => Math.round((b.origin[i]! - a.origin[i]!) / dx)) as V3;
  const offBlocks = offCells.map((c) => c / ab) as V3;
  // the block of b that block (i, j, k) of a lies in
  const inBlock = (i: number, j: number, k: number) => [Math.floor((i - offBlocks[0]) / r), Math.floor((j - offBlocks[1]) / r), Math.floor((k - offBlocks[2]) / r)];
  // pages are keyed by blocks at a cell size: a coarser window starts a new set (see the file comment)
  if (r !== 1) pages.clear();
  adoptScene(from, to);
  mark("reset");

  // page out: blocks of a with fuel that b won't cover
  const ad = activityDims(a.grid), bd = activityDims(b.grid);
  const hasBuf = device.createBuffer({ size: ad[0] * ad[1] * ad[2] * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  {
    const enc = device.createCommandEncoder();
    run(device, hasFuelSource(), { src: a.grid.dims as V3, dst: a.grid.dims as V3, off: [0, 0, 0], count: ad[0] * ad[1] * ad[2] }, [a.buffers.fuel, hasBuf], "window has fuel", enc);
    device.queue.submit([enc.finish()]);
  }
  const has = await readU32(device, hasBuf);
  mark("has");
  hasBuf.destroy();
  const outList: number[] = [], outKeys: string[] = [];
  // (pages are keyed by world blocks: windows on terrain move up and down too)
  const aBase = a.origin.map((o) => Math.round(o / dx / ab)) as V3;
  for (let k = 0; k < ad[2]; k++) for (let j = 0; j < ad[1]; j++) for (let i = 0; i < ad[0]; i++) {
    const id = i + ad[0] * (j + ad[1] * k);
    // (a window changing its cell size pages nothing out: see the file comment)
    if (!has[id] || r !== 1) continue;
    const inB = inBlock(i, j, k);
    if (inB.every((x, t) => x >= 0 && x < bd[t]!)) continue;
    outList.push(id);
    outKeys.push(blockKey([aBase[0] + i, aBase[1] + j, aBase[2] + k]));
  }
  if (outList.length) {
    const list = device.createBuffer({ size: outList.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(list, 0, new Uint32Array(outList));
    const bytes = outList.length * BLOCK_CELLS * 32;
    const stage = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    run(device, pageSource(true), { src: a.grid.dims as V3, dst: a.grid.dims as V3, off: [0, 0, 0], count: outList.length * BLOCK_CELLS }, [list, a.buffers.fuel, a.buffers.fuelX, stage], "window page out", enc);
    enc.copyBufferToBuffer(stage, 0, rb, 0, bytes);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    mark("pageout read");
    const data = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    for (const buf of [list, stage, rb]) buf.destroy();
    outKeys.forEach((key, s) => {
      const fuel = new Float32Array(BLOCK_CELLS * 4), fuelX = new Float32Array(BLOCK_CELLS * 4);
      for (let l = 0; l < BLOCK_CELLS; l++) {
        fuel.set(data.subarray((s * BLOCK_CELLS + l) * 8, (s * BLOCK_CELLS + l) * 8 + 4), l * 4);
        fuelX.set(data.subarray((s * BLOCK_CELLS + l) * 8 + 4, (s * BLOCK_CELLS + l) * 8 + 8), l * 4);
      }
      pages.set(key, { fuel, fuelX });
    });
  }

  mark("pageout");
  // gas, ground, activity and the old window's fuel, copied where the windows overlap
  copyOverlap(device, from, to, "ambient");
  mark("copy");
  // page in: blocks of b the fire has been to before (outside a)
  const bBase = b.origin.map((o) => Math.round(o / dx / ab)) as V3;
  const inList: number[] = [], inData: Float32Array<ArrayBuffer>[] = [];
  for (let k = 0; k < bd[2] && r === 1; k++) for (let j = 0; j < bd[1]; j++) for (let i = 0; i < bd[0]; i++) {
    const inA = [i + offBlocks[0], j + offBlocks[1], k + offBlocks[2]];
    if (inA.every((x, t) => x >= 0 && x < ad[t]!)) continue;
    const key = blockKey([bBase[0] + i, bBase[1] + j, bBase[2] + k]);
    const page = pages.get(key);
    if (!page) continue;
    inList.push(i + bd[0] * (j + bd[1] * k));
    const d = new Float32Array(BLOCK_CELLS * 8);
    for (let l = 0; l < BLOCK_CELLS; l++) { d.set(page.fuel.subarray(l * 4, l * 4 + 4), l * 8); d.set(page.fuelX.subarray(l * 4, l * 4 + 4), l * 8 + 4); }
    inData.push(d);
    pages.delete(key);
  }
  if (inList.length) {
    const list = device.createBuffer({ size: inList.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(list, 0, new Uint32Array(inList));
    const stage = device.createBuffer({ size: inList.length * BLOCK_CELLS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    inData.forEach((d, s) => device.queue.writeBuffer(stage, s * BLOCK_CELLS * 32, d));
    const e3 = device.createCommandEncoder();
    run(device, pageSource(false), { src: b.grid.dims as V3, dst: b.grid.dims as V3, off: [0, 0, 0], count: inList.length * BLOCK_CELLS }, [list, b.buffers.fuel, b.buffers.fuelX, stage], "window page in", e3);
    device.queue.submit([e3.finish()]);
    list.destroy();
    stage.destroy();
  }
  mark("pagein");
  await device.queue.onSubmittedWorkDone();
  mark("gpu");
  for (const ub of garbage.splice(0)) ub.destroy();
  if ((globalThis as { __windowTimings?: boolean }).__windowTimings) console.log(`[window] migrate ${T.slice(1).map(([n, t], i) => `${n} ${(t - T[i]![1]).toFixed(0)}`).join(", ")}`);
}


/** Copies `from`'s state into `to` where the two windows overlap (any origins, `to`'s cells a whole
 * multiple of `from`'s): gas, air, pressure, velocity, the old window's fuel over `to`'s freshly laid
 * scene, soil, activity, and the sparks and water parcels (into `to`'s coordinates). Outside the
 * overlap `to` gets still ambient air ("ambient": a window move) or keeps what it has ("keep": a
 * nested child moved, filled from its parent first). */
export function copyOverlap(device: GPUDevice, from: FireSim, to: FireSim, outside: "ambient" | "keep"): void {
  const a = from.solver, b = to.solver, dx = a.grid.dx, ab = ACTIVITY_BLOCK;
  const r = Math.max(1, Math.round(b.grid.dx / dx));
  const offCells = [0, 1, 2].map((i) => Math.round((b.origin[i]! - a.origin[i]!) / dx)) as V3;
  const offBlocks = offCells.map((c) => c / ab) as V3;
  const ad = activityDims(a.grid), bd = activityDims(b.grid);
  const fill = outside === "ambient" ? "value" : "keep";
  const enc = device.createCommandEncoder();
  const ad3 = a.grid.dims as V3, bd3 = b.grid.dims as V3;
  const Ta = a.params.ambient;
  const cells = { src: ad3, dst: bd3, off: offCells, count: b.grid.cells, r };
  const cell = (buf: keyof FireSolver["buffers"], type: "vec4f" | "f32", v: [number, number, number, number]) =>
    run(device, remapSource(type, fill), { ...cells, v }, [a.buffers[buf], b.buffers[buf]], `window ${buf}`, enc);
  cell("q", "vec4f", [Ta, 0, 0, 0]);
  cell("q2", "vec4f", [1, 0, 0, 0]);
  cell("pressure", "f32", [0, 0, 0, 0]);
  cell("expansion", "f32", [0, 0, 0, 0]);
  // fuel: only where a had it -- b's freshly laid scene fuel stays elsewhere
  run(device, remapFuelSource(), cells, [a.buffers.fuel, a.buffers.fuelX, b.buffers.fuel, b.buffers.fuelX], "window fuel", enc);
  const p = a.params, still: V3 = p.windStrength > 0 ? [p.wind[0], p.wind[1], p.wind[2]] : [0, 0, 0];
  run(device, remapFacesSource(fill === "keep"), { ...cells, count: b.grid.faces, v: [...still, 0] }, [a.buffers.velocity, b.buffers.velocity], "window velocity", enc);
  const col = (d: V3): V3 => [d[0], 1, d[2]];
  run(device, remapSource("vec2f", fill), { src: col(ad3), dst: col(bd3), off: [offCells[0], 0, offCells[2]], count: b.grid.dims[0] * b.grid.dims[2], v: [0, Ta, 0, 0], r }, [a.buffers.soil, b.buffers.soil], "window soil", enc);
  run(device, remapActivitySource(fill === "keep"), { src: ad as V3, dst: bd as V3, off: offBlocks, count: bd[0] * bd[1] * bd[2], r }, [a.buffers.active, b.buffers.active], "window activity", enc);
  // particles: into the new window's coordinates (sparks in cells, water in metres)
  enc.copyBufferToBuffer(from.sparks.particles, 0, to.sparks.particles, 0, Math.min(from.sparks.particles.size, to.sparks.particles.size));
  enc.copyBufferToBuffer(from.spray.parcels, 0, to.spray.parcels, 0, Math.min(from.spray.parcels.size, to.spray.parcels.size));
  device.queue.submit([enc.finish()]);
  {
    const e2 = device.createCommandEncoder();
    const n = [0, 0, 0] as V3;
    // (sparks are in cells: into b's, which may be r of a's)
    run(device, translateSource(), { src: [2, 0, 0], dst: n, off: n, count: to.sparks.count, v: [-offCells[0], -offCells[1], -offCells[2], 0], scale: 1 / r }, [to.sparks.particles], "window sparks", e2);
    run(device, translateSource(), { src: [3, 0, 0], dst: n, off: n, count: to.spray.count, v: [-offCells[0] * dx, -offCells[1] * dx, -offCells[2] * dx, 0] }, [to.spray.parcels], "window water", e2);
    device.queue.submit([e2.finish()]);
  }

}

/** A window that refines (its cells halved, e.g. the eye came back to a fire it had coarsened for): `to`, inside
 * `from`'s footprint at a whole fraction of its cells, starts from it as a nested child does (nest.ts prolong --
 * gas and air interpolated, its own fuel laid fresh at its resolution and scaled to what is left), and takes its
 * sparks and water parcels. (Puddles and the fuel pages start afresh: the surface map keeps the burnt ground.) */
export async function prolongWindow(device: GPUDevice, from: FireSim, to: FireSim, pages: FuelPages): Promise<void> {
  const a = from.solver, b = to.solver, dx = a.grid.dx;
  a.flushFuel();
  pages.clear();
  adoptScene(from, to);
  const nest = new Nest(device, a, b);
  const enc = device.createCommandEncoder({ label: "window refine" });
  nest.prolong(enc);
  enc.copyBufferToBuffer(from.sparks.particles, 0, to.sparks.particles, 0, Math.min(from.sparks.particles.size, to.sparks.particles.size));
  enc.copyBufferToBuffer(from.spray.parcels, 0, to.spray.parcels, 0, Math.min(from.spray.parcels.size, to.spray.parcels.size));
  const offCells = [0, 1, 2].map((i) => Math.round((b.origin[i]! - a.origin[i]!) / dx)) as V3;
  const n = [0, 0, 0] as V3;
  run(device, translateSource(), { src: [2, 0, 0], dst: n, off: n, count: to.sparks.count, v: [-offCells[0], -offCells[1], -offCells[2], 0], scale: dx / b.grid.dx }, [to.sparks.particles], "window sparks", enc);
  run(device, translateSource(), { src: [3, 0, 0], dst: n, off: n, count: to.spray.count, v: [-offCells[0] * dx, -offCells[1] * dx, -offCells[2] * dx, 0] }, [to.spray.parcels], "window water", enc);
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  nest.destroy();
  for (const ub of garbage.splice(0)) ub.destroy();
}

/** `to` takes `from`'s scene -- parameters, sources, the scene's fuel laid fresh at its own grid
 * (beds, deposits, trees, objects), tools' settings, what is drawn -- before any state is copied
 * over it (a window move; a nested child, then filled from its parent). */
export function adoptScene(from: FireSim, to: FireSim): void {
  const a = from.solver, b = to.solver;
  // JS-side state
  Object.assign(b.params, structuredClone(a.params));
  b.emitters.length = 0;
  b.emitters.push(...a.emitters);
  b.starter = a.starter;
  b.obstacle = a.obstacle;
  b.scenePieces = a.scenePieces;
  b.sceneLeaves = a.sceneLeaves;
  b.sceneObjects = a.sceneObjects;
  Object.assign(to.sparks.settings, from.sparks.settings);
  Object.assign(to.spray.settings, from.spray.settings);
  to.spray.sources.length = 0;
  to.spray.sources.push(...from.spray.sources);
  // the scene's fuel, everywhere in the new window (copied state overwrites it below)
  b.beds = a.beds;
  b.deposits = a.deposits;
  b.trees = a.trees;
  b.fields = a.trees.map((t) => oakFuel(b.grid, t, b.origin).field);
  b.reset();
  // (reset restores the scene's objects; keep the user's as well, and lay all wood fresh)
  for (const o of a.objects) if (!b.objects.includes(o)) b.addObject(o);
  b.flushFuel();
  b.time = a.time;
  // (the status line and the pressure solve's iteration cap carry over until b's first stats)
  b.lastIterations = a.lastIterations;
  b.activeFraction = Math.min(1, (a.activeFraction * a.grid.cells) / b.grid.cells);
  // what is drawn: everything the old window had (reset put back only the scene's)
  b.pieces.length = 0;
  b.pieces.push(...a.pieces);
  b.leaves = a.leaves;
}

export interface WindowOptions {
  /** Most cells the window may hold (memory: ~270 bytes a cell) -- room for fire... */
  budget: number;
  /** ...and the most it grows to just to hold smoke, steam and used air. */
  smokeBudget: number;
  /** Blocks of margin kept between activity and the window's sides / top. */
  margin: number;
  marginTop: number;
  /** Fraction of the new extent added as headroom on a side that grows. */
  headroom: number;
  /** Shrink when the window is this many times what activity needs, for `shrinkAfter` s. */
  shrinkRatio: number;
  shrinkAfter: number;
  /** Seconds between window changes, at least. */
  cooldown: number;
  /** The coarsest cells (m) a window may take on for a fire that outgrew its budget (each step doubles them); 0: never. */
  maxDx: number;
}

export const DEFAULT_WINDOW: WindowOptions = { budget: 6e6, smokeBudget: 3e6, margin: 2, marginTop: 3, headroom: 0.4, shrinkRatio: 2.5, shrinkAfter: 8, cooldown: 2, maxDx: 0 };

/**
 * Decides where the window should be. `check` reads the solver's activity and returns a new
 * window when the fire needs one (or null).
 */
export class WindowManager {
  readonly pages: FuelPages = new Map();
  private lastChange = -Infinity;
  private shrinkSince: number | null = null;
  /** Where the fire was at the last check (world m: flame-hot blocks), or null: none, or not checked yet. */
  fire: { lo: V3; hi: V3 } | null = null;
  constructor(readonly options: WindowOptions = { ...DEFAULT_WINDOW }) {}

  reset(): void {
    this.pages.clear();
    this.lastChange = -Infinity;
    this.shrinkSince = null;
  }

  /** `keep`: world boxes that must stay inside (emitters, moving or burning objects).
   *
   * Two boxes, from the solver's activity: what the window MUST hold -- the fire (flame-hot gas,
   * burnable gas, pyrolysing fuel) with a margin, and anything in `keep` -- and what it would
   * like to -- everything the fire has made (smoke, steam, used air). It grows to hold what it
   * would like to while that fits the budget; at the budget it holds still, and moves only when
   * the fire itself reaches its edge (re-centred on the fire, so the next move is a way off).
   * Smoke beyond a budget-limited window is let go; fire never is. */
  async check(device: GPUDevice, solver: FireSolver, keep: { lo: V3; hi: V3 }[] = []): Promise<WindowPlan | null> {
    const o = this.options, now = solver.time, g = solver.grid, dx = g.dx, ab = ACTIVITY_BLOCK;
    if (now - this.lastChange < o.cooldown) return null;
    const [act, hot] = await Promise.all([readU32(device, solver.buffers.active), readU32(device, solver.buffers.activeHot)]);
    const bd = activityDims(g);
    // (block coordinates count up from the window's floor: a world's ground need not be at y = 0)
    const base = solver.origin.map((v, i) => (i === 1 ? 0 : Math.round(v / dx / ab))) as V3;
    const box = () => ({ lo: [Infinity, Infinity, Infinity] as V3, hi: [-Infinity, -Infinity, -Infinity] as V3 });
    const grow = (b: { lo: V3; hi: V3 }, w: number[]) => { for (let t = 0; t < 3; t++) { b.lo[t] = Math.min(b.lo[t]!, w[t]!); b.hi[t] = Math.max(b.hi[t]!, w[t]! + 1); } };
    const want = box(), must = box();
    for (let k = 0; k < bd[2]; k++) for (let j = 0; j < bd[1]; j++) for (let i = 0; i < bd[0]; i++) {
      const id = i + bd[0] * (j + bd[1] * k);
      if (act[id]! < 2) continue;
      const w = [base[0] + i, j, base[2] + k];
      grow(want, w);
      if (hot[id]) grow(must, w);
    }
    for (const b of keep) {
      const l = b.lo.map((x) => Math.floor(x / dx / ab)), h = b.hi.map((x) => Math.ceil(x / dx / ab) - 1);
      grow(must, l); grow(must, h); grow(want, l); grow(want, h);
    }
    this.fire = Number.isFinite(must.lo[0])
      ? { lo: [must.lo[0] * ab * dx, solver.origin[1] + must.lo[1] * ab * dx, must.lo[2] * ab * dx], hi: [must.hi[0] * ab * dx, solver.origin[1] + must.hi[1] * ab * dx, must.hi[2] * ab * dx] }
      : null;
    if (!Number.isFinite(want.lo[0])) return null;
    const pad = (b: { lo: V3; hi: V3 }) => ({ lo: [b.lo[0] - o.margin, 0, b.lo[2] - o.margin] as V3, hi: [b.hi[0] + o.margin, b.hi[1] + o.marginTop, b.hi[2] + o.margin] as V3 });
    let W = pad(want), Mb = Number.isFinite(must.lo[0]) ? pad(must) : null;
    // the fire needs room when it comes within a block of an edge (the margin sizes the new
    // window; as the trigger it grew a campfire's box, designed tight around its fire, by half)
    let Mt = Mb ? { lo: [must.lo[0] - 1, 0, must.lo[2] - 1] as V3, hi: [must.hi[0] + 1, must.hi[1] + 1, must.hi[2] + 1] as V3 } : null;
    const cur = { lo: base, hi: [base[0] + bd[0], bd[1], base[2] + bd[2]] as V3 };
    // the plan's cell size: dx, or twice it for a fire that outgrew the budget
    let cell = dx;
    const vol = (l: V3, h: V3) => (h[0] - l[0]) * (h[1] - l[1]) * (h[2] - l[2]) * ab ** 3;
    // (a window at its budget can't grow: the fire's flicker above its top is let go, not chased)
    const capped = vol(cur.lo, cur.hi) >= 0.8 * o.budget;
    const inside = (b: { lo: V3; hi: V3 }) => [0, 1, 2].every((t) => b.lo[t]! >= cur.lo[t]! && (b.hi[t]! <= cur.hi[t]! || (t === 1 && capped && b === Mt)));
    let next: { lo: V3; hi: V3 } | null = null;
    if (!inside(W)) {
      // grow (and move): the union, with headroom on the sides that grew
      const nl = [0, 1, 2].map((t) => Math.min(W.lo[t]!, cur.lo[t]!)) as V3, nh = [0, 1, 2].map((t) => Math.max(W.hi[t]!, cur.hi[t]!)) as V3;
      for (let t = 0; t < 3; t++) {
        const room = Math.max(1, Math.round((nh[t]! - nl[t]!) * o.headroom));
        if (t !== 1 && nl[t]! < cur.lo[t]!) nl[t] = nl[t]! - room;
        if (nh[t]! > cur.hi[t]!) nh[t] = nh[t]! + room;
      }
      if (vol(nl, nh) <= o.smokeBudget) next = { lo: nl, hi: nh };
      else if (Mb && Mt && !inside(Mt)) {
        // the fire itself needs more room: grow for it (with headroom), within the budget
        const fl = [0, 1, 2].map((t) => Math.min(Mb!.lo[t]!, cur.lo[t]!)) as V3, fh = [0, 1, 2].map((t) => Math.max(Mb!.hi[t]!, cur.hi[t]!)) as V3;
        for (let t = 0; t < 3; t++) {
          const room = Math.max(1, Math.round((fh[t]! - fl[t]!) * o.headroom));
          if (t !== 1 && fl[t]! < cur.lo[t]!) fl[t] = fl[t]! - room;
          if (fh[t]! > cur.hi[t]!) fh[t] = fh[t]! + room;
        }
        if (vol(fl, fh) <= o.budget) next = { lo: fl, hi: fh };
        else if (2 * dx <= o.maxDx * (1 + 1e-6) && [0, 2].some((t) => Mt!.lo[t]! < cur.lo[t]! || Mt!.hi[t]! > cur.hi[t]!) && vol([fl[0]!, 0, fl[2]!], [fh[0]!, Mt.hi[1]!, fh[2]!]) > o.budget) {
          // ...and it doesn't fit the budget at these cells: it reached a side, and its footprint up to its
          // own top is over the budget (a flare reaching the top is let go, as ever). The same budget at
          // cells twice the size holds a fire twice as wide (blocks halve: the plan from here on is in the new ones)
          const half = (b: { lo: V3; hi: V3 }) => ({ lo: b.lo.map((v, t) => (t === 1 ? 0 : Math.floor(v / 2))) as V3, hi: b.hi.map((v) => Math.ceil(v / 2)) as V3 });
          cell = 2 * dx;
          next = half({ lo: fl, hi: fh });
          W = half(W);
          Mb = half(Mb);
          Mt = half(Mt);
        }
      }
      if (!next && Mb && Mt && !inside(Mt)) {
        // at the budget and the fire is at the edge: as big as the budget allows, on the fire
        const ext = [0, 1, 2].map((t) => Math.max(Mb!.hi[t]! - Mb!.lo[t]!, cur.hi[t]! - cur.lo[t]!)) as V3;
        const f = Math.min(1, Math.cbrt(o.budget / (ext[0] * ext[1] * ext[2] * ab ** 3)));
        next = { lo: [0, 0, 0], hi: [0, 0, 0] };
        for (let t = 0; t < 3; t++) {
          const e = Math.max(Mb.hi[t]! - Mb.lo[t]!, Math.floor(ext[t]! * f));
          const mid = (Mb.lo[t]! + Mb.hi[t]!) / 2;
          next.lo[t] = t === 1 ? 0 : Math.round(mid - e / 2);
          next.hi[t] = next.lo[t]! + e;
        }
        // a fire bigger than the window can't be held whole, and re-centring on it every check
        // moved the window every couple of seconds (each a hitch) for little gain: hold still
        // until its middle has moved a quarter of the window
        const bigger = [0, 2].some((t) => Mb!.hi[t]! - Mb!.lo[t]! > cur.hi[t]! - cur.lo[t]!);
        const shift = Math.max(...[0, 2].map((t) => Math.abs((next!.lo[t]! + next!.hi[t]!) - (cur.lo[t]! + cur.hi[t]!)) / 2 / (cur.hi[t]! - cur.lo[t]!)));
        // (a window under its budget grows to it first)
        if (bigger && shift < 0.25 && vol(cur.lo, cur.hi) >= 0.8 * o.budget) next = null;
      }
      if (next) this.shrinkSince = null;
    } else if (vol(cur.lo, cur.hi) > o.shrinkRatio * vol(W.lo, W.hi) && vol(cur.lo, cur.hi) > o.smokeBudget) {
      // (only a window over its comfortable size shrinks: below it, idle blocks cost little and
      // a growing fire would only grow it back -- two moves, two hitches)
      this.shrinkSince ??= now;
      if (now - this.shrinkSince >= o.shrinkAfter) {
        const room = (t: number) => Math.max(1, Math.round((W.hi[t]! - W.lo[t]!) * o.headroom * 0.5));
        next = { lo: [W.lo[0] - room(0), 0, W.lo[2] - room(2)], hi: [W.hi[0] + room(0), W.hi[1] + room(1), W.hi[2] + room(2)] };
        this.shrinkSince = null;
      }
    } else this.shrinkSince = null;
    if ((globalThis as { __windowTimings?: boolean }).__windowTimings) {
      const f = (b: { lo: V3; hi: V3 } | null) => (b ? `${b.lo.join(",")}..${b.hi.join(",")}` : "-");
      console.log(`[window] check t=${now.toFixed(1)} cur ${f(cur)} want ${f(W)} must ${f(Mb)} budget ${(o.budget / 1e6).toFixed(2)}M smoke ${(o.smokeBudget / 1e6).toFixed(2)}M -> ${f(next)}`);
    }
    if (!next) return null;
    // never over the budget. What gives first is height above the fire (smoke let go higher up),
    // then width beyond the fire (down to a block around it), then the fire's own top; only a
    // fire wider than the budget is cut at its sides, keeping its middle (each axis scaled alike).
    // (Scaling every axis alike from the start cut a campfire's tall plume box narrower than its
    // fire -- the next check grew it back, and the window flipped between two sizes every couple
    // of seconds.)
    const fitted = (b: { lo: V3; hi: V3 }) => vol(b.lo, b.hi) <= o.budget;
    const area = (b: { lo: V3; hi: V3 }) => (b.hi[0]! - b.lo[0]!) * (b.hi[2]! - b.lo[2]!) * ab ** 3;
    const floorY = Mt ? Mt.hi[1]! : 2;
    if (!fitted(next)) next.hi[1] = Math.max(floorY, Math.floor(o.budget / area(next)));
    if (!fitted(next) && Mt) {
      const f = Math.sqrt(o.budget / vol(next.lo, next.hi));
      for (const t of [0, 2]) {
        const e = Math.max(Mt.hi[t]! - Mt.lo[t]!, Math.floor((next.hi[t]! - next.lo[t]!) * f));
        const mid = (Mt.lo[t]! + Mt.hi[t]!) / 2;
        next.lo[t] = Math.round(mid - e / 2);
        next.hi[t] = next.lo[t]! + e;
      }
    }
    if (!fitted(next)) next.hi[1] = Math.max(2, Math.floor(o.budget / area(next)));
    const v = vol(next.lo, next.hi);
    if (v > o.budget) {
      const f = Math.cbrt(o.budget / v), c = Mb ?? W;
      for (let t = 0; t < 3; t++) {
        const e = Math.max(2, Math.floor((next.hi[t]! - next.lo[t]!) * f));
        const mid = (c.lo[t]! + c.hi[t]!) / 2;
        next.lo[t] = t === 1 ? 0 : Math.round(mid - e / 2);
        next.hi[t] = next.lo[t]! + e;
      }
    }
    // sizes in steps (4 blocks across, 2 up) so they repeat: a window of a size seen before
    // reuses its compiled kernels (pipelines.ts), and a pure move compiles nothing
    for (let t = 0; t < 3; t++) {
      const q = t === 1 ? 2 : 4, ext = next.hi[t]! - next.lo[t]!;
      const want2 = Math.max(q, Math.ceil(ext / q) * q);
      if (t === 1) next.hi[t] = next.lo[t]! + want2;
      else { next.lo[t] = next.lo[t]! - Math.floor((want2 - ext) / 2); next.hi[t] = next.lo[t]! + want2; }
    }
    // (rounding up can overshoot the budget: trim whole steps off the top while it is above the
    // fire, then off the widest side while it is wider than the fire, then off the fire's own top, and
    // only then into the fire's sides -- cutting its sides first made a window that lost its sides one
    // check and its top the next, flipping between the two every couple of seconds)
    // (Mt is the fire's blocks and one around: a trim may take that one)
    const wider = (t: number) => !Mt || next!.hi[t]! - next!.lo[t]! - 4 >= Mt.hi[t]! - Mt.lo[t]! - 2;
    while (vol(next.lo, next.hi) > o.budget) {
      if (next.hi[1]! - 2 >= floorY) { next.hi[1] = next.hi[1]! - 2; continue; }
      const t = [0, 2].reduce((a, b) => (next!.hi[b]! - next!.lo[b]! > next!.hi[a]! - next!.lo[a]! ? b : a));
      const side = wider(t) ? t : [0, 2].find(wider);
      if (side === undefined && next.hi[1]! - 2 >= 2) { next.hi[1] = next.hi[1]! - 2; continue; }
      const u = side ?? t;
      if (next.hi[u]! - next.lo[u]! <= 4) break;
      next.lo[u] = next.lo[u]! + 2;
      next.hi[u] = next.hi[u]! - 2;
    }
    if (cell === dx && [0, 1, 2].every((t) => next!.lo[t] === cur.lo[t] && next!.hi[t] === cur.hi[t])) return null;
    this.lastChange = now;
    const B = ab * cell;
    return {
      origin: [next.lo[0] * B, solver.origin[1], next.lo[2] * B],
      dims: [0, 1, 2].map((t) => (next!.hi[t]! - next!.lo[t]!) * ab) as V3,
      ...(cell !== dx ? { dx: cell } : {}),
      ...(Mb ? { must: { lo: [Mb.lo[0] * B, Mb.lo[2] * B] as [number, number], hi: [Mb.hi[0] * B, Mb.hi[2] * B] as [number, number] } } : {}),
    };
  }
}

/** A window's grid (for building its solver): the plan's dims at the current cell size. */
export function planGrid(plan: WindowPlan, dx: number): { dims: V3; height: number; origin: V3 } {
  return { dims: plan.dims, height: plan.dims[1] * dx, origin: plan.origin };
}
