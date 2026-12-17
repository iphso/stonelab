/**
 * WGSL for the two-fluid air/water solver (Wretborn, Stomakhin & Batty, "A unified
 * multi-scale method for simulating two-phase immiscible flows", SIGGRAPH Asia 2026) -- the
 * WebGPU port of src/stonelab/twofluid3d.py, kernel for kernel. See that module for the
 * method by paper section; the Python is the reference these kernels are checked against
 * (apps/twofluid/scripts/check.ts).
 *
 * Grid layout matches webgpu-compute-kit's GridPoissonSolver: cell (i,j,k) at
 * i + nx (j + ny k); faces MAC-packed (u faces, then v at offV, then w at offW), face
 * (i,j,k) of axis a at i + fx (j + fy k) with f = dims + e_a. Axis 1 (y) is up.
 *
 * Particles: pos = (x, y, z, V) with V = 0 for a free slot; radius = the drag radius of the
 * droplet the particle stands for (its equivalent sphere unless set); vel = (vx, vy, vz, tag), where
 * tag < 0 marks a particle the nozzle just made (it moves with its own velocity on its
 * first advection) and otherwise holds the submerged fraction at the particle after the
 * last step (phi_q, Eq. 25: dispersed when below phi_UR) -- the renderer colours by it.
 *
 * Every particle volume is assumed <= h^3 (the nozzle and seeding use (h/2)^3): the GIMP
 * clamped box (Eq. 10) then has side h and density V/h^3, and its weights against the
 * grid's control volumes are exactly trilinear -- a fixed 2x2x2 stencil.
 *
 * Particle-to-grid sums use fixed-point i32 atomics (WGSL has no float atomics): SCALE_M
 * for volume fractions, SCALE_P for momentum fractions, SCALE_D for the dispersed-radius
 * sums.
 */

export const WG = 64;

export const SCALE_M = 2 ** 26;
export const SCALE_P = 2 ** 24;
export const SCALE_D = 2 ** 20;

/** Side bits of Params.openMask: x- 1, x+ 2, y- 4, y+ 8, z- 16, z+ 32. */
export function openMask(sides: string): number {
  let m = 0;
  for (const t of sides.match(/[xyz][+-]/g) ?? []) m |= 1 << (2 * "xyz".indexOf(t[0]!) + (t[1] === "+" ? 1 : 0));
  return m;
}

export const PARAMS_WGSL = `
struct Params {
  dims: vec3u, numParticles: u32,
  h: f32, dt: f32, rhoS: f32, rhoA: f32,
  mu: f32, g: f32, phiR: f32, phiUR: f32,
  gammaDt: f32, psiR: f32, psiNL: f32, psiVM: f32,
  flip: f32, height: f32, openMask: u32, drag: u32,
  nozzle: vec4f,
  offV: u32, offW: u32, numFaces: u32, numCells: u32,
};
`;
/** Bytes of Params (see packParams in solver.ts). */
export const PARAMS_BYTES = 112;

const COMMON = `
${PARAMS_WGSL}
@group(0) @binding(0) var<uniform> P: Params;
const WG: u32 = ${WG}u;
const EPS_M: f32 = 1e-9;
const PI: f32 = 3.14159265358979;
fn linearId(gid: vec3u, nwg: vec3u) -> u32 { return gid.x + gid.y * nwg.x * WG; }
fn dimsI() -> vec3i { return vec3i(P.dims); }
fn cellIndex(c: vec3i) -> u32 { let d = dimsI(); return u32(c.x + d.x * (c.y + d.y * c.z)); }
fn cellCoords(i: u32) -> vec3i { let d = P.dims; return vec3i(i32(i % d.x), i32((i / d.x) % d.y), i32(i / (d.x * d.y))); }
fn inCells(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < dimsI()); }
fn faceDims(a: u32) -> vec3i { var d = dimsI(); d[a] = d[a] + 1; return d; }
fn faceBase(a: u32) -> u32 { if (a == 1u) { return P.offV; } if (a == 2u) { return P.offW; } return 0u; }
fn faceIndex(a: u32, f: vec3i) -> u32 { let d = faceDims(a); return faceBase(a) + u32(f.x + d.x * (f.y + d.y * f.z)); }
fn inFaces(a: u32, f: vec3i) -> bool { return all(f >= vec3i(0)) && all(f < faceDims(a)); }
fn faceAxis(i: u32) -> u32 { if (i >= P.offW) { return 2u; } if (i >= P.offV) { return 1u; } return 0u; }
fn faceCoords(i: u32) -> vec3i {
  let a = faceAxis(i);
  let d = vec3u(faceDims(a));
  let j = i - faceBase(a);
  return vec3i(i32(j % d.x), i32((j / d.x) % d.y), i32(j / (d.x * d.y)));
}
fn unit(a: u32) -> vec3i { var e = vec3i(0); e[a] = 1; return e; }
fn isOpen(a: u32, hi: bool) -> bool { return (P.openMask & (1u << (2u * a + select(0u, 1u, hi)))) != 0u; }
/** A boundary face on a wall (not an open side). */
fn isWallFace(a: u32, f: vec3i) -> bool {
  return (f[a] == 0 && !isOpen(a, false)) || (f[a] == dimsI()[a] && !isOpen(a, true));
}
/** A wall face's normal velocity: zero, or the nozzle's inflow through the x- wall. */
fn wallVelocity(a: u32, f: vec3i) -> f32 {
  if (a != 0u || f.x != 0 || P.nozzle.w == 0.0) { return 0.0; }
  let y = (f32(f.y) + 0.5) * P.h - P.nozzle.x;
  let z = (f32(f.z) + 0.5) * P.h - P.nozzle.y;
  return select(0.0, P.nozzle.w, y * y + z * z < P.nozzle.z * P.nozzle.z);
}
/** Node offsets of a field: cells (0.5, 0.5, 0.5), faces of axis a 0 along a. */
fn nodeOffset(a: u32) -> vec3f { var o = vec3f(0.5); if (a < 3u) { o[a] = 0.0; } return o; }
fn toFix(v: f32, s: f32) -> i32 { return i32(clamp(round(v * s), -2.0e9, 2.0e9)); }
/** Ambient hydrostatic pressure one cell outside open side (a, hi) next to cell c (p = 0
 * a half cell above the top). */
fn ghostPressure(a: u32, hi: bool, c: vec3i) -> f32 {
  if (a == 1u) { return select(P.rhoA * P.g * (P.height + P.h), 0.0, hi); }
  let yc = (f32(c.y) + 0.5) * P.h;
  return P.rhoA * P.g * (P.height + 0.5 * P.h - yc);
}
`;

/** Trilinear sampler of face field `buf` (axis a), clamped to the field (grid_sample's
 * border padding, align_corners). */
function sampleFaceFn(buf: string): string {
  return `
fn sample_${buf}(a: u32, X: vec3f) -> f32 {
  let n = faceDims(a);
  let g = clamp(X / P.h - nodeOffset(a), vec3f(0.0), vec3f(n - vec3i(1)));
  let i0 = min(vec3i(floor(g)), max(n - vec3i(2), vec3i(0)));
  let fr = g - vec3f(i0);
  var s = 0.0;
  for (var q = 0u; q < 8u; q = q + 1u) {
    let o = vec3i(i32(q & 1u), i32((q >> 1u) & 1u), i32((q >> 2u) & 1u));
    let w = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) * select(1.0 - fr.z, fr.z, o.z == 1);
    let c = min(i0 + o, n - vec3i(1));
    s = s + w * ${buf}[faceIndex(a, c)];
  }
  return s;
}`;
}

/** The 2x2x2 trilinear (= GIMP, for V <= h^3) stencil of a particle at x against nodes
 * at (k + off) h: lower node and fractions. */
const STENCIL = `
struct Stencil { i0: vec3i, fr: vec3f };
fn stencil(x: vec3f, off: vec3f) -> Stencil {
  let g = x / P.h - off;
  let i0 = vec3i(floor(g));
  return Stencil(i0, g - vec3f(i0));
}
fn corner(q: u32) -> vec3i { return vec3i(i32(q & 1u), i32((q >> 1u) & 1u), i32((q >> 2u) & 1u)); }
fn cornerWeight(s: Stencil, o: vec3i) -> f32 {
  return select(1.0 - s.fr.x, s.fr.x, o.x == 1) * select(1.0 - s.fr.y, s.fr.y, o.y == 1) * select(1.0 - s.fr.z, s.fr.z, o.z == 1);
}
/** Cell index with the particle mirrored across the walls (Eqs. 16-17's reflected particles). */
fn foldCell(c: vec3i) -> vec3i {
  let n = dimsI();
  var r = c;
  for (var a = 0u; a < 3u; a = a + 1u) {
    if (r[a] < 0) { r[a] = -1 - r[a]; }
    if (r[a] >= n[a]) { r[a] = 2 * n[a] - 1 - r[a]; }
  }
  return clamp(r, vec3i(0), n - vec3i(1));
}
`;

function linear(bound: string, body: string): string {
  return `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  if (id >= ${bound}) { return; }
${body}
}`;
}

/** Semi-Lagrangian advection of the ambient face velocity (one axis per face), walls set to
 * their own normal velocity. Velocity at a face: its own component, the other two averaged
 * from the four faces around it. */
export function advectAirSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> ua: array<f32>;
@group(0) @binding(2) var<storage, read_write> uaOut: array<f32>;
${sampleFaceFn("ua")}
/** Component b of the ambient velocity at the cell c, clamped into the grid. */
fn cellComp(b: u32, c0: vec3i) -> f32 {
  let c = clamp(c0, vec3i(0), dimsI() - vec3i(1));
  return 0.5 * (ua[faceIndex(b, c)] + ua[faceIndex(b, c + unit(b))]);
}
${linear("P.numFaces", `
  let a = faceAxis(id);
  let f = faceCoords(id);
  if (isWallFace(a, f)) { uaOut[id] = wallVelocity(a, f); return; }
  var vel = vec3f(0.0);
  for (var b = 0u; b < 3u; b = b + 1u) {
    if (b == a) { vel[b] = ua[id]; continue; }
    // c2f(f2c(u_b)) along a: the mean of the two cells either side (one at a boundary)
    let lo = f - unit(a);
    let n = dimsI()[a];
    if (f[a] == 0) { vel[b] = cellComp(b, f); }
    else if (f[a] == n) { vel[b] = cellComp(b, lo); }
    else { vel[b] = 0.5 * (cellComp(b, lo) + cellComp(b, f)); }
  }
  let X = (vec3f(f) + nodeOffset(a)) * P.h;
  uaOut[id] = sample_ua(a, X - P.dt * vel);`)}`;
}

/** Particles: RK2 in the last submerged face velocity (a fresh nozzle particle uses its own),
 * removal through open sides, clamping and normal-velocity zeroing at walls. */
export function advectParticlesSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> us: array<f32>;
@group(0) @binding(2) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vel: array<vec4f>;
${sampleFaceFn("us")}
fn velAt(X: vec3f) -> vec3f { return vec3f(sample_us(0u, X), sample_us(1u, X), sample_us(2u, X)); }
${linear("P.numParticles", `
  var p = pos[id];
  if (p.w == 0.0) { return; }
  var v = vel[id];
  var x = p.xyz;
  if (v.w < 0.0) {
    x = x + P.dt * v.xyz;
    v.w = 1.0;
  } else {
    let k1 = velAt(x);
    let k2 = velAt(x + P.dt * k1);
    x = x + P.dt * 0.5 * (k1 + k2);
  }
  let ext = vec3f(P.dims) * P.h;
  for (var a = 0u; a < 3u; a = a + 1u) {
    if ((x[a] < 0.0 && isOpen(a, false)) || (x[a] > ext[a] && isOpen(a, true))) {
      pos[id] = vec4f(0.0);
      vel[id] = vec4f(0.0);
      return;
    }
  }
  let eps = 1e-5 * P.h;
  for (var a = 0u; a < 3u; a = a + 1u) {
    x[a] = clamp(x[a], eps, ext[a] - eps);
    if ((x[a] <= eps && v[a] < 0.0) || (x[a] >= ext[a] - eps && v[a] > 0.0)) { v[a] = 0.0; }
  }
  pos[id] = vec4f(x, p.w);
  vel[id] = v;`)}`;
}

/** Zero the fixed-point accumulators (cells: phi, dispersed r sum, dispersed weight; faces:
 * mass, momentum). */
export function clearSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read_write> cellAcc: array<i32>;
@group(0) @binding(2) var<storage, read_write> faceAcc: array<i32>;
${linear("max(3u * P.numCells, 2u * P.numFaces)", `
  if (id < 3u * P.numCells) { cellAcc[id] = 0; }
  if (id < 2u * P.numFaces) { faceAcc[id] = 0; }`)}`;
}

/** Rasterize (Sec. 6.1): the raw submerged fraction on cells (folded at walls) and the
 * submerged volume and momentum fractions on faces (Eq. 11; nodes outside dropped).
 * cellAcc[0..numCells) is phi_raw; faceAcc[0..numFaces) mass, [numFaces..2 numFaces) momentum. */
export function splatSource(): string {
  return `${COMMON}
${STENCIL}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> cellAcc: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> faceAcc: array<atomic<i32>>;
${linear("P.numParticles", `
  let p = pos[id];
  if (p.w == 0.0) { return; }
  let m = p.w / (P.h * P.h * P.h);
  let v = vel[id].xyz;
  let sc = stencil(p.xyz, vec3f(0.5));
  for (var q = 0u; q < 8u; q = q + 1u) {
    let o = corner(q);
    let w = cornerWeight(sc, o);
    if (w > 0.0) { atomicAdd(&cellAcc[cellIndex(foldCell(sc.i0 + o))], toFix(w * m, ${SCALE_M}.0)); }
  }
  for (var a = 0u; a < 3u; a = a + 1u) {
    let sf = stencil(p.xyz, nodeOffset(a));
    for (var q = 0u; q < 8u; q = q + 1u) {
      let o = corner(q);
      let f = sf.i0 + o;
      let w = cornerWeight(sf, o);
      if (w <= 0.0 || !inFaces(a, f)) { continue; }
      let i = faceIndex(a, f);
      atomicAdd(&faceAcc[i], toFix(w * m, ${SCALE_M}.0));
      atomicAdd(&faceAcc[P.numFaces + i], toFix(w * m * v[a], ${SCALE_P}.0));
    }
  }`)}`;
}

/** Submerged face velocity from the sums (valid where a particle reached), as the first
 * extrapolation layer. */
export function faceVelocitySource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> faceAcc: array<i32>;
@group(0) @binding(2) var<storage, read_write> ext: array<vec2f>;
${linear("P.numFaces", `
  let m = f32(faceAcc[id]) / ${SCALE_M}.0;
  let mom = f32(faceAcc[P.numFaces + id]) / ${SCALE_P}.0;
  ext[id] = select(vec2f(0.0, 0.0), vec2f(mom / m, 1.0), m > 0.0);`)}`;
}

/** One extrapolation layer (mean of valid 6-neighbours in the same face array). */
export function extrapolateSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> extIn: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> extOut: array<vec2f>;
${linear("P.numFaces", `
  let e = extIn[id];
  if (e.y > 0.0) { extOut[id] = e; return; }
  let a = faceAxis(id);
  let f = faceCoords(id);
  var s = 0.0;
  var n = 0.0;
  for (var k = 0u; k < 6u; k = k + 1u) {
    var g = f;
    g[k / 2u] = g[k / 2u] + select(-1, 1, (k & 1u) == 1u);
    if (!inFaces(a, g)) { continue; }
    let o = extIn[faceIndex(a, g)];
    if (o.y > 0.0) { s = s + o.x; n = n + 1.0; }
  }
  extOut[id] = select(e, vec2f(s / max(n, 1.0), 1.0), n > 0.0);`)}`;
}

/** The submerged face velocity used this step: extrapolated where valid, else the ambient. */
export function submergedVelocitySource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> ext: array<vec2f>;
@group(0) @binding(2) var<storage, read> ua: array<f32>;
@group(0) @binding(3) var<storage, read_write> usOld: array<f32>;
${linear("P.numFaces", `
  let e = ext[id];
  usOld[id] = select(ua[id], e.x, e.y > 0.0);`)}`;
}

/** Fraction correction (Sec. 6.2, Eqs. 18-20), part 1: closing of {phi_raw > phi_R} (dilate,
 * then erode; the domain is padded by replication at walls and by "outside" at open sides). */
export function fractionClosedSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> cellAcc: array<i32>;
@group(0) @binding(2) var<storage, read_write> closed: array<u32>;
fn rawPhi(c: vec3i) -> f32 { return f32(cellAcc[cellIndex(c)]) / ${SCALE_M}.0; }
fn padInside(c: vec3i) -> bool {
  let n = dimsI();
  if (any(c < vec3i(-1)) || any(c > n)) { return false; }
  for (var a = 0u; a < 3u; a = a + 1u) {
    if ((c[a] == -1 && isOpen(a, false)) || (c[a] == n[a] && isOpen(a, true))) { return false; }
  }
  return rawPhi(clamp(c, vec3i(0), n - vec3i(1))) > P.phiR;
}
fn dilated(c: vec3i) -> bool {
  if (padInside(c)) { return true; }
  for (var k = 0u; k < 6u; k = k + 1u) {
    var g = c;
    g[k / 2u] = g[k / 2u] + select(-1, 1, (k & 1u) == 1u);
    if (padInside(g)) { return true; }
  }
  return false;
}
${linear("P.numCells", `
  let c = cellCoords(id);
  var ero = dilated(c);
  for (var k = 0u; k < 6u && ero; k = k + 1u) {
    var g = c;
    g[k / 2u] = g[k / 2u] + select(-1, 1, (k & 1u) == 1u);
    ero = dilated(g);
  }
  closed[id] = select(0u, 1u, ero || rawPhi(c) > P.phiR);`)}`;
}

/** Fraction correction, part 2: closed cells saturate to 1, except the boundary layer (a
 * face neighbour outside), which gets the smoothed Heaviside of Eq. 20; the rest keep phi_raw. */
export function fractionSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> cellAcc: array<i32>;
@group(0) @binding(2) var<storage, read> closed: array<u32>;
@group(0) @binding(3) var<storage, read_write> phi: array<f32>;
${linear("P.numCells", `
  let c = cellCoords(id);
  let raw = f32(cellAcc[id]) / ${SCALE_M}.0;
  if (closed[id] == 0u) { phi[id] = raw; return; }
  var deep = true;
  for (var k = 0u; k < 6u; k = k + 1u) {
    var g = c;
    g[k / 2u] = g[k / 2u] + select(-1, 1, (k & 1u) == 1u);
    deep = deep && closed[cellIndex(clamp(g, vec3i(0), dimsI() - vec3i(1)))] != 0u;
  }
  if (deep) { phi[id] = 1.0; return; }
  let Phi = clamp((P.phiR - raw) * P.h, -0.5 * P.h, 0.0);
  let y = clamp(P.phiR - 0.5 - Phi / (0.5 * P.h), -1.0, 1.0);
  phi[id] = 0.5 * (1.0 + y + sin(PI * y) / PI);`)}`;
}

/** Dispersed classification (Eqs. 25-27): phi at the particle (folded cell weights); a
 * dispersed particle adds its drag radius to the cells' effective-radius sums. */
export function dispersedSource(): string {
  return `${COMMON}
${STENCIL}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read> phi: array<f32>;
@group(0) @binding(4) var<storage, read_write> cellAcc: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read> radius: array<f32>;
${linear("P.numParticles", `
  let p = pos[id];
  if (p.w == 0.0) { return; }
  let sc = stencil(p.xyz, vec3f(0.5));
  var phq = 0.0;
  for (var q = 0u; q < 8u; q = q + 1u) {
    let o = corner(q);
    phq = phq + cornerWeight(sc, o) * phi[cellIndex(foldCell(sc.i0 + o))];
  }
  vel[id].w = phq;
  if (phq >= P.phiUR) { return; }
  let r = radius[id] / P.h;
  for (var q = 0u; q < 8u; q = q + 1u) {
    let o = corner(q);
    let w = cornerWeight(sc, o);
    if (w <= 0.0) { continue; }
    let i = cellIndex(foldCell(sc.i0 + o));
    atomicAdd(&cellAcc[P.numCells + i], toFix(w * r, ${SCALE_D}.0));
    atomicAdd(&cellAcc[2u * P.numCells + i], toFix(w, ${SCALE_D}.0));
  }`)}`;
}

/** Per cell: the closure's effective radius, alpha and mixture density (Eqs. 22-28), and
 * the cell-centred slip (for the transverse slip components at faces). */
export function cellClosureSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> cellAcc: array<i32>;
@group(0) @binding(3) var<storage, read> ua: array<f32>;
@group(0) @binding(4) var<storage, read> usOld: array<f32>;
@group(0) @binding(5) var<storage, read_write> closure: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> slipC: array<vec4f>;
${linear("P.numCells", `
  let c = cellCoords(id);
  let ph = phi[id];
  let num = f32(cellAcc[P.numCells + id]);
  let den = f32(cellAcc[2u * P.numCells + id]);
  let rUR = select(0.0, num / den, den > 0.0) * P.h;
  let alpha = select(1.0, min(ph / P.phiUR, 1.0), den > 0.0);
  let rhoMix = ph * P.rhoS + (1.0 - ph) * P.rhoA;
  let rR = sqrt(9.0 * P.gammaDt * P.dt * P.mu / (2.0 * rhoMix));
  closure[id] = vec4f(alpha * rR + (1.0 - alpha) * P.psiR * rUR, alpha, rhoMix, ph);
  var s = vec4f(0.0);
  for (var b = 0u; b < 3u; b = b + 1u) {
    let i0 = faceIndex(b, c);
    let i1 = faceIndex(b, c + unit(b));
    s[b] = 0.5 * ((ua[i0] - usOld[i0]) + (ua[i1] - usOld[i1]));
  }
  slipC[id] = s;`)}`;
}

/** Per face: the drag closure (Eqs. 29-33), explicit forces (gravity, the explicit half of
 * virtual mass, Eqs. 43-44), and the elimination of the face's coupled momentum equations
 * (face_solve in twofluid.py): coef = (As, Aa, Bs, Ba) with u_s = As - dt Bs Gp,
 * u_a = Aa - dt Ba Gp; the mixture flux F = phs As + pha Aa and the Poisson coefficient
 * beta = phs Bs + pha Ba. Walls: their own velocity, beta = 0. */
export function faceSolveSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> closure: array<vec4f>;
@group(0) @binding(2) var<storage, read> slipC: array<vec4f>;
@group(0) @binding(3) var<storage, read> ua: array<f32>;
@group(0) @binding(4) var<storage, read> usOld: array<f32>;
@group(0) @binding(5) var<storage, read_write> coef: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> flux: array<f32>;
@group(0) @binding(7) var<storage, read_write> beta: array<f32>;
${linear("P.numFaces", `
  let a = faceAxis(id);
  let f = faceCoords(id);
  if (isWallFace(a, f)) {
    let w = wallVelocity(a, f);
    coef[id] = vec4f(w, w, 0.0, 0.0);
    flux[id] = w;
    beta[id] = 0.0;
    return;
  }
  let n = dimsI()[a];
  let lo = clamp(f - unit(a), vec3i(0), dimsI() - vec3i(1));
  let hi = clamp(f, vec3i(0), dimsI() - vec3i(1));
  let cl = closure[cellIndex(lo)];
  let ch = closure[cellIndex(hi)];
  let sl = slipC[cellIndex(lo)];
  let sh = slipC[cellIndex(hi)];
  // c2f: the mean of the two cells (a boundary face copies its one cell -- lo == hi there)
  let phs = 0.5 * (cl.w + ch.w);
  let pha = 1.0 - phs;
  let rhof = 0.5 * (cl.z + ch.z);
  // c2f_w: weighted by the submerged fraction
  let W = cl.w + ch.w;
  let rf = max(select(0.5 * (cl.x + ch.x), (cl.x * cl.w + ch.x * ch.w) / W, W > 0.0), 1e-9);
  let af = select(0.5 * (cl.y + ch.y), (cl.y * cl.w + ch.y * ch.w) / W, W > 0.0);
  let u_s = usOld[id];
  let u_a = ua[id];
  let du = u_a - u_s;
  var slip2 = du * du;
  for (var b = 0u; b < 3u; b = b + 1u) {
    if (b == a) { continue; }
    let t = 0.5 * (sl[b] + sh[b]);
    slip2 = slip2 + t * t;
  }
  let slip = sqrt(slip2);
  let pp = phs * pha;
  let DL = pp * 9.0 * P.mu / (2.0 * rf * rf);
  var DNL = 0.0;
  if (P.drag == 0u) {
    DNL = P.psiNL * (1.0 - af) * pp * 3.0 * rhof * slip / (8.0 * rf);
  } else {
    let Re = 2.0 * rf * P.rhoA * slip / P.mu;
    DNL = (1.0 - af) * DL * 0.15 * pow(Re, 0.687);
  }
  let DVM = pp * P.rhoA * P.psiVM / P.dt;
  let K = P.dt * (DL + DNL + DVM);
  let grav = select(0.0, P.dt * P.g, a == 1u);
  let uts = u_s - pha * P.rhoA * P.psiVM / P.rhoS * du - grav;
  let uta = u_a + phs * P.psiVM * du - grav;
  let ms = max(phs * P.rhoS, EPS_M);
  let ma = max(pha * P.rhoA, EPS_M);
  let det = ms * ma + K * (ms + ma);
  let As = ((ma + K) * ms * uts + K * ma * uta) / det;
  let Aa = (K * ms * uts + (ms + K) * ma * uta) / det;
  let Bs = ((ma + K) * phs + K * pha) / det;
  let Ba = (K * phs + (ms + K) * pha) / det;
  coef[id] = vec4f(As, Aa, Bs, Ba);
  flux[id] = phs * As + pha * Aa;
  beta[id] = phs * Bs + pha * Ba;`)}`;
}

/** Right-hand side of  sum_f beta_f (p_c - p_nb) = -div(F) h^2 / dt  (+ beta p_ghost at open
 * sides; the kit's solver treats an off-grid neighbour as p = 0). */
export function rhsSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> flux: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> rhs: array<f32>;
${linear("P.numCells", `
  let c = cellCoords(id);
  var div = 0.0;
  var b = 0.0;
  for (var a = 0u; a < 3u; a = a + 1u) {
    let i0 = faceIndex(a, c);
    let i1 = faceIndex(a, c + unit(a));
    div = div + flux[i1] - flux[i0];
    if (c[a] == 0 && isOpen(a, false)) { b = b + beta[i0] * ghostPressure(a, false, c); }
    if (c[a] == dimsI()[a] - 1 && isOpen(a, true)) { b = b + beta[i1] * ghostPressure(a, true, c); }
  }
  rhs[id] = -div * P.h / P.dt + b;`)}`;
}

/** Velocity update from the pressure (Eq. 35 back-substituted): new submerged and ambient
 * face velocities; the ambient takes the submerged where there is no ambient (Sec. 6.4). */
export function projectSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> pressure: array<f32>;
@group(0) @binding(2) var<storage, read> coef: array<vec4f>;
@group(0) @binding(3) var<storage, read> closure: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> usNew: array<f32>;
@group(0) @binding(5) var<storage, read_write> ua: array<f32>;
${linear("P.numFaces", `
  let a = faceAxis(id);
  let f = faceCoords(id);
  if (isWallFace(a, f)) {
    let w = wallVelocity(a, f);
    usNew[id] = w;
    ua[id] = w;
    return;
  }
  let n = dimsI()[a];
  let lo = f - unit(a);
  var Gp = 0.0;
  if (f[a] == 0) { Gp = (pressure[cellIndex(f)] - ghostPressure(a, false, f)) / P.h; }
  else if (f[a] == n) { Gp = (ghostPressure(a, true, lo) - pressure[cellIndex(lo)]) / P.h; }
  else { Gp = (pressure[cellIndex(f)] - pressure[cellIndex(lo)]) / P.h; }
  let k = coef[id];
  let s = k.x - P.dt * k.z * Gp;
  let am = k.y - P.dt * k.w * Gp;
  let cl = closure[cellIndex(clamp(lo, vec3i(0), dimsI() - vec3i(1)))].w;
  let ch = closure[cellIndex(clamp(f, vec3i(0), dimsI() - vec3i(1)))].w;
  let pha = 1.0 - 0.5 * (cl + ch);
  usNew[id] = s;
  ua[id] = select(s, am, pha > 1e-9);`)}`;
}

/** FLIP/PIC update of the particles (Eq. 45) from the change in the submerged face velocity. */
export function g2pSource(): string {
  return `${COMMON}
${STENCIL}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read> usOld: array<f32>;
@group(0) @binding(4) var<storage, read> usNew: array<f32>;
${linear("P.numParticles", `
  let p = pos[id];
  if (p.w == 0.0) { return; }
  var v = vel[id];
  for (var a = 0u; a < 3u; a = a + 1u) {
    let sf = stencil(p.xyz, nodeOffset(a));
    var dv = 0.0;
    var pic = 0.0;
    for (var q = 0u; q < 8u; q = q + 1u) {
      let o = corner(q);
      let f = sf.i0 + o;
      let w = cornerWeight(sf, o);
      if (w <= 0.0 || !inFaces(a, f)) { continue; }
      let i = faceIndex(a, f);
      dv = dv + w * (usNew[i] - usOld[i]);
      pic = pic + w * usNew[i];
    }
    v[a] = P.flip * (v[a] + dv) + (1.0 - P.flip) * pic;
  }
  vel[id] = v;`)}`;
}

/** Step statistics into stats (u32): [0] max speed (f32 bits; particles and ambient faces),
 * [1] live particles, [2] dispersed particles. A workgroup reduction, then one atomic each. */
export function statsSource(): string {
  return `${COMMON}
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read> ua: array<f32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;
var<workgroup> wMax: array<f32, ${WG}>;
var<workgroup> wLive: array<u32, ${WG}>;
var<workgroup> wDisp: array<u32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let id = linearId(gid, nwg);
  var s = 0.0;
  var live = 0u;
  var disp = 0u;
  if (id < P.numParticles) {
    let p = pos[id];
    if (p.w > 0.0) {
      let v = vel[id];
      s = length(v.xyz);
      live = 1u;
      disp = select(0u, 1u, v.w >= 0.0 && v.w < P.phiUR);
    }
  }
  if (id < P.numFaces) { s = max(s, abs(ua[id])); }
  wMax[li] = s;
  wLive[li] = live;
  wDisp[li] = disp;
  workgroupBarrier();
  for (var k = ${WG / 2}u; k > 0u; k = k >> 1u) {
    if (li < k) {
      wMax[li] = max(wMax[li], wMax[li + k]);
      wLive[li] = wLive[li] + wLive[li + k];
      wDisp[li] = wDisp[li] + wDisp[li + k];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    atomicMax(&stats[0], bitcast<u32>(wMax[0]));
    atomicAdd(&stats[1], wLive[0]);
    atomicAdd(&stats[2], wDisp[0]);
  }
}`;
}
