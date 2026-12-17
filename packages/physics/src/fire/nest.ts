// Nesting: a fine window (child) inside a coarse one (parent), as limited-area weather models nest
// grids -- the coarse level is the truth everywhere, the fine one adds detail where someone can
// see it and never contradicts it:
//   prolong   a new child starts from the parent: gas and air interpolated, its own fuel (laid
//             fresh from the scene, at its resolution) scaled to what the parent has left of it
//   relax     after each child step, a rim of the child (`rim` cells deep, on every side but the
//             floor) is pulled toward the parent (Davies relaxation): what flows in comes from the
//             parent, and the child's edge fades into it
//   restrict  then the parent's cells inside the child's interior take the child's averages (gas,
//             air, velocity, fuel by mass) -- two-way: the parent knows what the child resolved
// Both step the same dt, the parent first (FireSim steps its child after itself). Positions are
// in parent cells: the child's corner is at `off` (in doubles on the CPU, then f32), `ratio`
// child cells to a parent cell (2, 4: any, not just whole numbers).
import { computePipeline } from "../stack/pipelines.js";
import { ACTIVITY_BLOCK, activityDims } from "../grid/activity.js";
import type { FireSolver } from "./solver.js";

/** Activity count a relaxed block is held at (solver.ts ACTIVE_HOLD). */
const HOLD = 8;
const WG = 64;

interface Dims3 { dims: readonly number[] }

function header(p: Dims3, c: Dims3): string {
  const [px, py, pz] = p.dims, [cx, cy, cz] = c.dims;
  return /* wgsl */ `
struct Nest { off: vec4f, ratio: vec4f } // off: child corner in parent cells, w: rim (child cells) | ratio: x child per parent, y relax strength, z ambient T
@group(0) @binding(0) var<uniform> N: Nest;
const PD = vec3i(${px}, ${py}, ${pz});
const CD = vec3i(${cx}, ${cy}, ${cz});
fn pIndex(c: vec3i) -> u32 { let k = clamp(c, vec3i(0), PD - 1); return u32(k.x + PD.x * (k.y + PD.y * k.z)); }
fn cIndex(c: vec3i) -> u32 { return u32(c.x + CD.x * (c.y + CD.y * c.z)); }
fn cCoords(id: u32) -> vec3i { let i = i32(id); return vec3i(i % CD.x, (i / CD.x) % CD.y, i / (CD.x * CD.y)); }
fn pCoords(id: u32) -> vec3i { let i = i32(id); return vec3i(i % PD.x, (i / PD.x) % PD.y, i / (PD.x * PD.y)); }
fn fdims(d: vec3i, a: u32) -> vec3i { var e = d; e[a] = e[a] + 1; return e; }
fn fcount(d: vec3i, a: u32) -> u32 { let e = fdims(d, a); return u32(e.x * e.y * e.z); }
fn fbase(d: vec3i, a: u32) -> u32 { var b = 0u; if (a >= 1u) { b = fcount(d, 0u); } if (a == 2u) { b = b + fcount(d, 1u); } return b; }
// a face index -> (axis, face coords) for grid dims d
fn faceOf(d: vec3i, id: u32) -> vec4i {
  var a = 0u;
  if (id >= fcount(d, 0u) + fcount(d, 1u)) { a = 2u; } else if (id >= fcount(d, 0u)) { a = 1u; }
  let e = fdims(d, a);
  let l = i32(id - fbase(d, a));
  return vec4i(l % e.x, (l / e.x) % e.y, l / (e.x * e.y), i32(a));
}
fn faceIdx(d: vec3i, a: u32, f: vec3i) -> u32 { let e = fdims(d, a); let k = clamp(f, vec3i(0), e - 1); return fbase(d, a) + u32(k.x + e.x * (k.y + e.y * k.z)); }
// a child cell's centre, a child face's centre, in parent cell units
fn cellInP(c: vec3i) -> vec3f { return N.off.xyz + (vec3f(c) + 0.5) / N.ratio.x; }
fn faceInP(a: u32, f: vec3i) -> vec3f { var x = (vec3f(f) + 0.5) / N.ratio.x; x[a] = f32(f[a]) / N.ratio.x; return N.off.xyz + x; }
// depth into the child from its sides and top (child cells; the floor is ground, not an edge)
fn rimDepth(x: vec3f) -> f32 {
  let d = min(min(x.x, f32(CD.x) - x.x), min(x.z, f32(CD.z) - x.z));
  return min(d, f32(CD.y) - x.y);
}
// the outward normal of the nearest side or the top
fn rimNormal(x: vec3f) -> vec3f {
  var n = vec3f(-1.0, 0.0, 0.0);
  var d = x.x;
  if (f32(CD.x) - x.x < d) { d = f32(CD.x) - x.x; n = vec3f(1.0, 0.0, 0.0); }
  if (x.z < d) { d = x.z; n = vec3f(0.0, 0.0, -1.0); }
  if (f32(CD.z) - x.z < d) { d = f32(CD.z) - x.z; n = vec3f(0.0, 0.0, 1.0); }
  if (f32(CD.y) - x.y < d) { n = vec3f(0.0, 1.0, 0.0); }
  return n;
}
// the child's own velocity at cell c (from its faces)
fn childVel(c: vec3i) -> vec3f {
  let k = clamp(c, vec3i(0), CD - 1);
  return 0.5 * vec3f(
    cvel[faceIdx(CD, 0u, k)] + cvel[faceIdx(CD, 0u, k + vec3i(1, 0, 0))],
    cvel[faceIdx(CD, 1u, k)] + cvel[faceIdx(CD, 1u, k + vec3i(0, 1, 0))],
    cvel[faceIdx(CD, 2u, k)] + cvel[faceIdx(CD, 2u, k + vec3i(0, 0, 1))]);
}
// relaxation where the flow comes in; a tenth of it where the child's own flow leaves (Davies relaxation at an
// outflow edge is a lid: a cold parent over the child held its plume down and the fire choked)
fn inflow(x: vec3f, c: vec3i) -> f32 {
  let un = dot(childVel(c), rimNormal(x));
  return mix(1.0, 0.1, smoothstep(0.0, 0.3, un));
}
`;
}

/** Trilinear lookups into the parent's cell-centred vec4 fields and its MAC faces (x in parent cells). */
function parentLookups(): string {
  return /* wgsl */ `
fn sampleCells(x: vec3f) -> array<vec4f, 2> {
  let g = x - 0.5;
  let b = vec3i(floor(g));
  let f = g - floor(g);
  var a = vec4f(0.0);
  var o = vec4f(0.0);
  for (var k = 0; k < 8; k++) {
    let d = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let w = select(1.0 - f.x, f.x, d.x == 1) * select(1.0 - f.y, f.y, d.y == 1) * select(1.0 - f.z, f.z, d.z == 1);
    let i = pIndex(b + d);
    a += w * pq[i];
    o += w * pq2[i];
  }
  return array<vec4f, 2>(a, o);
}
fn sampleFace(a: u32, x: vec3f) -> f32 {
  var g = x - 0.5;
  g[a] = x[a];
  let b = vec3i(floor(g));
  let f = g - floor(g);
  var s = 0.0;
  for (var k = 0; k < 8; k++) {
    let d = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let w = select(1.0 - f.x, f.x, d.x == 1) * select(1.0 - f.y, f.y, d.y == 1) * select(1.0 - f.z, f.z, d.z == 1);
    s += w * pvel[faceIdx(PD, a, b + d)];
  }
  return s;
}
`;
}

function entry(count: string, body: string): string {
  return `@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  if (id >= ${count}) { return; }
${body}
}`;
}

/** Child cells: from the parent -- everywhere ("prolong") or in the rim ("relax", Davies weights). */
function cellsSource(p: FireSolver, c: FireSolver, mode: "prolong" | "relax"): string {
  const [bx, by] = activityDims(c.grid);
  return `${header(p.grid, c.grid)}
@group(0) @binding(1) var<storage, read> pq: array<vec4f>;
@group(0) @binding(2) var<storage, read> pq2: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> cq: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> cq2: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> actv: array<u32>;
${mode === "prolong" ? `@group(0) @binding(6) var<storage, read> pfuel: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> cfuel: array<vec4f>;
var<private> cvel: array<f32, 1>;` : `@group(0) @binding(6) var<storage, read> cvel: array<f32>;`}
// (the parent's faces aren't read here)
var<private> pvel: array<f32, 1>;
${parentLookups()}
${entry(`${c.grid.cells}u`, `  let c = cCoords(id);
  let x = vec3f(c) + 0.5;
  var a = 1.0;
  ${mode === "relax" ? `let d = rimDepth(x);
  if (d >= N.off.w) { return; }
  // (1 at the edge, 0 at the rim's inner side)
  a = N.ratio.y * pow(1.0 - d / N.off.w, 2.0) * inflow(x, c);` : ""}
  let s = sampleCells(cellInP(c));
  cq[id] = mix(cq[id], s[0], a);
  cq2[id] = mix(cq2[id], s[1], a);
  // a block that took something from the parent simulates it
  let v = cq[id];
  if (v.x > N.ratio.z + 5.0 || v.y > 1e-3 || v.z > 2e-3 || v.w > 1e-3 || cq2[id].x < 0.99) {
    let b = c / ${ACTIVITY_BLOCK};
    let bi = u32(b.x + ${bx} * (b.y + ${by} * b.z));
    actv[bi] = max(actv[bi], ${HOLD}u);
  }
  ${mode === "prolong" ? `// the child's fuel, laid fresh at its resolution, scaled to what the parent has left there
  let pi = pIndex(vec3i(floor(cellInP(c))));
  let pf = pfuel[pi];
  var f = cfuel[id];
  if (pf.w > 0.0 && f.w > 0.0) {
    // (only how much is left: the child's fuel keeps its own temperature -- a coarse cell's is no guide to its
    // parts: taking it cooled a campfire's kindling below catching, and raising the child's to it lit whole
    // coarse blocks of grass at once. Where the fire burns, the gas the child takes from the parent relights it)
    let left = clamp(pf.x / pf.w, 0.0, 1.0);
    if (left < 0.99) {
      let wet = select(0.0, pf.z / pf.x, pf.x > 0.0);
      f.x = f.x * left;
      f.z = f.x * wet;
    }
    cfuel[id] = f;
  }` : ""}`)}`;
}

/** Child faces: from the parent's velocity -- everywhere or in the rim. */
function facesSource(p: FireSolver, c: FireSolver, mode: "prolong" | "relax"): string {
  return `${header(p.grid, c.grid)}
@group(0) @binding(1) var<storage, read> pvel: array<f32>;
@group(0) @binding(2) var<storage, read_write> cvel: array<f32>;
// (pq / pq2 aren't read here)
var<private> pq: array<vec4f, 1>;
var<private> pq2: array<vec4f, 1>;
${parentLookups()}
${entry(`${c.grid.faces}u`, `  let f = faceOf(CD, id);
  let a = u32(f.w);
  var w = 1.0;
  ${mode === "relax" ? `var x = vec3f(f.xyz) + 0.5;
  x[a] = f32(f[a]);
  let d = rimDepth(x);
  if (d >= N.off.w) { return; }
  w = N.ratio.y * pow(1.0 - d / N.off.w, 2.0) * inflow(x, vec3i(floor(x)));` : ""}
  cvel[id] = mix(cvel[id], sampleFace(a, faceInP(a, f.xyz)), w);`)}`;
}

/** The child cells (lo .. hi) whose centres are in parent cell p, if all are in the child's
 * interior (past the rim, under the top's): vec3i lo, hi (exclusive) -- or hi.x < 0. */
const COVER_WGSL = /* wgsl */ `
fn covered(p: vec3i) -> array<vec3i, 2> {
  let lo = (vec3f(p) - N.off.xyz) * N.ratio.x;
  let hi = (vec3f(p) + 1.0 - N.off.xyz) * N.ratio.x;
  let a = vec3i(ceil(lo - 0.5));
  let b = vec3i(ceil(hi - 0.5));
  let r = i32(ceil(N.off.w));
  let ok = all(b > a) && a.x >= r && a.z >= r && a.y >= 0 && b.x <= CD.x - r && b.z <= CD.z - r && b.y <= CD.y - r;
  return array<vec3i, 2>(a, select(vec3i(-1), b, ok));
}
`;

/** Parent cells inside the child's interior: the child's averages -- gas and air, and fuel by mass. */
function restrictCellsSource(p: FireSolver, c: FireSolver): string {
  return `${header(p.grid, c.grid)}${COVER_WGSL}
@group(0) @binding(1) var<storage, read_write> pq: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> pq2: array<vec4f>;
@group(0) @binding(3) var<storage, read> cq: array<vec4f>;
@group(0) @binding(4) var<storage, read> cq2: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> pfuel: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> pfuelX: array<vec4f>;
@group(0) @binding(7) var<storage, read> cfuel: array<vec4f>;
@group(0) @binding(8) var<storage, read> cfuelX: array<vec4f>;
// (the child's faces aren't read here)
var<private> cvel: array<f32, 1>;
${entry(`${p.grid.cells}u`, `  let p = pCoords(id);
  let r = covered(p);
  if (r[1].x < 0) { return; }
  var a = vec4f(0.0);
  var o = vec4f(0.0);
  var f = vec4f(0.0);
  var n = 0.0;
  var wsum = 0.0;
  var t = 0.0;
  var core = 0.0;
  var diam = 0.0;
  var hottest = 0.0;
  var kind = 0.0;
  var most = -1.0;
  for (var k = r[0].z; k < r[1].z; k++) { for (var j = r[0].y; j < r[1].y; j++) { for (var i = r[0].x; i < r[1].x; i++) {
    let ci = cIndex(vec3i(i, j, k));
    a += cq[ci];
    o += cq2[ci];
    let cf = cfuel[ci];
    let cx = cfuelX[ci];
    f += cf;
    n += 1.0;
    let w = max(cf.x, 1e-6);
    wsum += w;
    t += w * cf.y;
    core += w * cx.x;
    diam += w * cx.w;
    hottest = max(hottest, cx.z);
    if (cf.x > most) { most = cf.x; kind = cx.y; }
  } } }
  pq[id] = a / n;
  pq2[id] = o / n;
  let m = f / n;
  // (a cell the parent laid fuel in keeps its laid density: the child's laid is at its own resolution)
  let laid = select(m.w, pfuel[id].w, pfuel[id].w > 0.0);
  pfuel[id] = vec4f(m.x, select(pfuel[id].y, t / wsum, m.x > 0.0), m.z, max(laid, m.x));
  if (m.x > 0.0) { pfuelX[id] = vec4f(core / wsum, kind, hottest, diam / wsum); }`)}`;
}

/** Parent faces inside the child's interior: the mean of the child faces on the same plane. */
function restrictFacesSource(p: FireSolver, c: FireSolver): string {
  return `${header(p.grid, c.grid)}${COVER_WGSL}
@group(0) @binding(1) var<storage, read_write> pvel: array<f32>;
@group(0) @binding(2) var<storage, read> cvel: array<f32>;
${entry(`${p.grid.faces}u`, `  let f = faceOf(PD, id);
  let a = u32(f.w);
  // the parent cells on both sides of the face must be covered
  var lo = f.xyz;
  lo[a] = lo[a] - 1;
  let r0 = covered(lo);
  let r1 = covered(f.xyz);
  if (r0[1].x < 0 || r1[1].x < 0) { return; }
  // the child face plane: the first child cells of the upper parent cell, on axis a
  var s = 0.0;
  var n = 0.0;
  var e0 = r1[0];
  var e1 = r1[1];
  e1[a] = e0[a] + 1;
  for (var k = e0.z; k < e1.z; k++) { for (var j = e0.y; j < e1.y; j++) { for (var i = e0.x; i < e1.x; i++) {
    s += cvel[faceIdx(CD, a, vec3i(i, j, k))];
    n += 1.0;
  } } }
  pvel[id] = s / n;`)}`;
}

/** The couplings between one parent window and one child window (both FireSolvers). */
export class Nest {
  /** Rim depth (child cells) relaxed toward the parent, and how hard (1: the parent's values at the edge). */
  readonly rim: number;
  strength = 1;
  private readonly uniform: GPUBuffer;
  private readonly k: Record<"cells" | "faces" | "rCells" | "rFaces" | "pCells" | "pFaces", { pipeline: GPUComputePipeline; group: GPUBindGroup; count: number }>;

  constructor(
    device: GPUDevice,
    readonly parent: FireSolver,
    readonly child: FireSolver,
    rim = ACTIVITY_BLOCK,
  ) {
    this.rim = rim;
    const pg = parent.grid, cg = child.grid;
    this.uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire nest" });
    // (in doubles: world corners run far past f32)
    const off = [0, 1, 2].map((i) => (child.origin[i]! - parent.origin[i]!) / pg.dx);
    device.queue.writeBuffer(this.uniform, 0, new Float32Array([...off, rim, pg.dx / cg.dx, this.strength, parent.params.ambient, 0]));
    const P = parent.buffers, C = child.buffers;
    const make = (code: string, label: string, buffers: GPUBuffer[], count: number) => {
      const pipeline = computePipeline(device, code, label);
      return { pipeline, count, group: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [this.uniform, ...buffers].map((buffer, binding) => ({ binding, resource: { buffer } })) }) };
    };
    const cellBufs = [P.q, P.q2, C.q, C.q2, C.active];
    this.k = {
      cells: make(cellsSource(parent, child, "relax"), "nest relax", [...cellBufs, C.velocity], cg.cells),
      faces: make(facesSource(parent, child, "relax"), "nest relax faces", [P.velocity, C.velocity], cg.faces),
      pCells: make(cellsSource(parent, child, "prolong"), "nest prolong", [...cellBufs, P.fuel, C.fuel], cg.cells),
      pFaces: make(facesSource(parent, child, "prolong"), "nest prolong faces", [P.velocity, C.velocity], cg.faces),
      rCells: make(restrictCellsSource(parent, child), "nest restrict", [P.q, P.q2, C.q, C.q2, P.fuel, P.fuelX, C.fuel, C.fuelX], pg.cells),
      rFaces: make(restrictFacesSource(parent, child), "nest restrict faces", [P.velocity, C.velocity], pg.faces),
    };
  }

  private run(pass: GPUComputePassEncoder, k: { pipeline: GPUComputePipeline; group: GPUBindGroup; count: number }): void {
    pass.setPipeline(k.pipeline);
    pass.setBindGroup(0, k.group);
    const groups = Math.ceil(k.count / WG);
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
  }

  /** A new child from the parent (once, after the child laid its scene's fuel). */
  prolong(encoder: GPUCommandEncoder): void {
    const pass = encoder.beginComputePass({ label: "fire nest prolong" });
    this.run(pass, this.k.pCells);
    this.run(pass, this.k.pFaces);
    pass.end();
  }

  /** After both stepped: the child's rim toward the parent, then the parent's covered cells from the child. */
  couple(pass: GPUComputePassEncoder): void {
    this.run(pass, this.k.cells);
    this.run(pass, this.k.faces);
    this.run(pass, this.k.rCells);
    this.run(pass, this.k.rFaces);
  }

  destroy(): void {
    this.uniform.destroy();
  }
}
