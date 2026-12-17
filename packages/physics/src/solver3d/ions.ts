// Unipolar corona ions for Solver3D's EHD stage (docs/solver3d.md section 13): steady ion
// continuity coupled to the electrostatics of electrostatics.ts, with the
// Kaptsov condition on the emitting electrodes, entirely on the GPU.
//
//   div(rho w) = div(D grad rho) - k rho,   w = s mu E (+ u),   -lap(phi) = (s rho + rho_ext) / eps0
//
// rho >= 0 is the ion charge density's magnitude, s = +-1 the ion polarity (the emitter's sign).
//
// Transport: cell-centred finite volumes on the electrostatics' links. A regular face carries the
// upwind drift flux rho_up w_f A (w_f = s mu (phi_c - phi_nb)/d, the same two-point field as the
// Poisson operator) plus diffusion D A (rho_c - rho_nb)/d. A cut link (cell -> electrode crossing at
// distance theta d) whose field drives ions into the electrode absorbs them (outflow rho_c w A); one
// whose field drives them out of an emitter injects rho_s w A, rho_s the emitter segment's surface
// charge density. The steady upwind operator is triangular in the order of decreasing s*phi (ions
// only drift downhill), so Jacobi sweeps converge exactly after as many sweeps as the longest ion
// path has cells -- no line solves, one cheap kernel per sweep.
//
// Kaptsov: the space-charge-limited surface field of an emitting segment stays at the onset field
// E_on. A segment's mean normal surface field is measured by Gauss over its cut links,
//   E_seg = sum A (V - phi_c) / (theta d) / A_seg,
// (the discrete flux; summed over a whole electrode it is exactly the flux through any enclosing
// surface, see electrodeCharges), with A_seg the true surface area, sum A |n_axis| over the links
// (n the electrode's unit normal at the crossing: sum_a n_a^2 = 1). rho_s is driven to
// E_seg = E_on by a per-segment multiplicative Rprop step, as stonelab.ehd's Picard corona: Kaptsov
// is a complementarity condition, so a segment either emits at onset or sits below it with
// rho_s -> 0. One segment per electrode by default; `segmentOf` splits an emitter into segments
// (e.g. azimuthal pieces of a disc edge).
//
// Sub-grid edge: an emitter whose real curvature the grid cannot resolve (a 0.26 mm disc edge
// on a ~1 mm grid) gets `subgrid`: each segment's Kaptsov field is not its resolved surface field
// but E_edge,k = g_k M_k, M_k a linear functional of phi (the radial field a few mm beyond the edge,
// averaged over the segment's arc: `discEdgeProbes`), with g_k = E_edge^L / M_k^L calibrated once
// against the grid's own space-charge-free solution and the axisymmetric solver's resolved Laplace
// edge field E_edge^L (stonelab.ehd on the same edge). g_k does not depend on the
// voltage, and calibrating per segment cancels what the Cartesian grid does to each piece of the
// edge. Segments of a sub-grid emitter without a probe (the disc faces) never emit.
// A probed segment injects not through its cut links but into an emission volume: the gas cells just
// beyond the edge (`emitCells`). Ions cross the unresolved sheath almost at once (the 2D solve holds
// ~1.5% of the space charge within 3 mm of the edge), but injected through a thin disc's face links
// they leave axially and build a cloud over the faces, inside the probe radius, that the real edge
// never has (+7-10% current at high voltage on a disc cell, grid-independent; docs/solver3d.md section 13).
//
// Sub-grid tips (tips.ts) may instead use measure "reciprocity": the tip field is the exact linear
// functional E_tip = E0 V + sum_c W_c s rho_c + c_near s I_tip, with W the discrete adjoint of the nested
// Laplace chain (nested.ts adjointTipWeights) and c_near the near-tip line charge the grid does not hold.
//
// The potential is split by superposition, phi = potScale phi_L + phi_q: phi_L the unit-potential
// Laplace solution (once, at construction), phi_q the space-charge part with grounded electrodes.
// The MGPCG then tests its tolerance against the space charge's right-hand side alone. Solving for
// the whole phi, the cut cells' Dirichlet terms dominate ||b||: near steady state a space-charge
// change sat below the tolerance, the warm-started solve did no iterations, the field froze, and
// the Kaptsov update chased a stale field into limit cycles (thousands of outer iterations near
// onset; docs/solver3d.md section 13).
//
// One outer iteration: rhs (space charge) -> MGPCG for phi_q (warm-started, a few iterations) ->
// phi -> segment fluxes and the Kaptsov update -> `sweeps` Jacobi transport sweeps. All of it is encoded
// without readbacks; `solve` reads the per-segment state only between batches to test convergence.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import { EPS0, electroRhs, type ElectroSystem } from "./electrostatics.js";
import { PeriodicPoisson, SC } from "./poisson.js";

const WG = 256;
const SEG_WG = 256;

const P = uniformStruct([
  ["nx", "u32"],
  ["ny", "u32"],
  ["nz", "u32"],
  ["n", "u32"],
  ["nSeg", "u32"],
  ["update", "u32"],
  ["hasU", "u32"],
  ["pad", "u32"],
  ["s", "f32"],
  ["mu", "f32"],
  ["D", "f32"],
  ["h", "f32"],
  ["hz", "f32"],
  ["potScale", "f32"],
  ["invEps0", "f32"],
  ["kLoss", "f32"],
  ["stepClip", "f32"],
  ["gainMax", "f32"],
] as const);

const P_BINDING = { P: { uniform: P, structName: "IonParams" } } as const;

const INDEX = /* wgsl */ `
fn wrapc(a: i32, n: u32) -> u32 { let m = i32(n); return u32(((a % m) + m) % m); }
fn at(i: i32, j: i32, k: i32) -> u32 { return wrapc(i, P.nx) + P.nx * (wrapc(j, P.ny) + P.ny * wrapc(k, P.nz)); }
fn ijk(c: u32) -> vec3i { return vec3i(i32(c % P.nx), i32((c / P.nx) % P.ny), i32(c / (P.nx * P.ny))); }`;

/** b = (s rho + rho_ext) / eps0 on the gas cells (the space-charge part phi_q). */
const RHS = {
  label: "solver3d/ions/rhs",
  workgroupSize: WG,
  bindings: {
    ...P_BINDING,
    coef: { storage: "array<vec4f>" },
    rho: { storage: "array<f32>" },
    rhoExt: { storage: "array<f32>" },
    b: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= P.n) { return; }
if (coef[index].w <= 0.0) { b[index] = 0.0; return; }
b[index] = (P.s * rho[index] + rhoExt[index]) * P.invEps0;`,
} as const;

/** phi = potScale phi_L + phi_q. */
const COMBINE = {
  label: "solver3d/ions/combine",
  workgroupSize: WG,
  bindings: {
    ...P_BINDING,
    phiL: { storage: "array<f32>" },
    phiQ: { storage: "array<f32>" },
    phi: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= P.n) { return; }
phi[index] = P.potScale * phiL[index] + phiQ[index];`,
} as const;

/** Under-relaxation of the ion density between outer iterations: save rho before the sweeps, then
 * rho = w rho + (1 - w) rho_saved after them (w = IonOptions.relax, held in `relaxW[0]`). */
const SAVE = {
  label: "solver3d/ions/save",
  workgroupSize: WG,
  bindings: { ...P_BINDING, rho: { storage: "array<f32>" }, rhoPrev: { storage: "array<f32>", access: "read_write" } },
  body: /* wgsl */ `
if (index >= P.n) { return; }
rhoPrev[index] = rho[index];`,
} as const;

const BLEND = {
  label: "solver3d/ions/blend",
  workgroupSize: WG,
  bindings: { ...P_BINDING, relaxW: { storage: "array<f32>" }, rhoPrev: { storage: "array<f32>" }, rho: { storage: "array<f32>", access: "read_write" } },
  body: /* wgsl */ `
if (index >= P.n) { return; }
let w = relaxW[0];
rho[index] = w * rho[index] + (1.0 - w) * rhoPrev[index];`,
} as const;

/** Flow coupling: the gas velocity from the flow solver's MAC buffer (vec4 per cell, u v w on the lower
 * faces) into ug, the same face nodes. */
const PULL_U = {
  label: "solver3d/ions/pull-u",
  workgroupSize: WG,
  bindings: {
    ...P_BINDING,
    vel: { storage: "array<vec4f>" },
    ug: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= P.n) { return; }
let v = vel[index];
ug[3u * index] = v.x;
ug[3u * index + 1u] = v.y;
ug[3u * index + 2u] = v.z;`,
} as const;

/** Flow coupling: the Coulomb force on the gas per unit gas mass, (s rho + rho_ext) E / rho_air, on each
 * cell's lower faces (the flow solver's momentum nodes), from the face-mean charge and the face field;
 * zero on faces that are not open between two gas cells. */
const FORCE = {
  label: "solver3d/ions/force",
  workgroupSize: WG,
  bindings: {
    ...P_BINDING,
    coef: { storage: "array<vec4f>" },
    phi: { storage: "array<f32>" },
    rho: { storage: "array<f32>" },
    rhoExt: { storage: "array<f32>" },
    fParams: { storage: "array<f32>" },
    force: { storage: "array<vec4f>", access: "read_write" },
  },
  preamble: INDEX,
  body: /* wgsl */ `
if (index >= P.n) { return; }
let p = ijk(index);
let invRhoAir = fParams[0];
var f = vec4f(0.0);
let qc = P.s * rho[index] + rhoExt[index];
for (var ax = 0u; ax < 3u; ax++) {
  if (coef[index][ax] <= 0.0) { continue; }
  var o = vec3i(0, 0, 0);
  o[ax] = -1;
  let m = at(p.x + o.x, p.y + o.y, p.z + o.z);
  let d = select(P.h, P.hz, ax == 2u);
  let qf = 0.5 * (qc + P.s * rho[m] + rhoExt[m]);
  f[ax] = qf * (phi[m] - phi[index]) / d * invRhoAir;
}
force[index] = f;`,
} as const;

/** fsrc += force (after the spray's gather has written fsrc for this step), or fsrc = force when nothing
 * else writes fsrc (fParams[1] = 1). */
const ADD_FORCE = {
  label: "solver3d/ions/add-force",
  workgroupSize: WG,
  bindings: {
    ...P_BINDING,
    fParams: { storage: "array<f32>" },
    force: { storage: "array<vec4f>" },
    fsrc: { storage: "array<vec4f>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= P.n) { return; }
fsrc[index] = select(fsrc[index], vec4f(0.0), fParams[1] > 0.5) + force[index];`,
} as const;

// Segment state, two vec4 per segment:
//   seg[2g]   = (A_seg, E_on, emits (1: through its cut links, 2: into its emission volume), candidate)
//   seg[2g+1] = (rho_s, Rprop gain, prevSign, sub-grid gain g_k (0: the resolved Gauss field))
// diag[2g]   = (Kaptsov field, I_emitted, I_collected, ratio)
// diag[2g+1] = (Gauss surface field, probe M_k, 0, 0)
/** One workgroup per segment: Gauss surface field, emitted and collected currents, Kaptsov update. */
const SEGMENT = {
  label: "solver3d/ions/segment",
  workgroupSize: SEG_WG,
  bindings: {
    ...P_BINDING,
    phi: { storage: "array<f32>" },
    rho: { storage: "array<f32>" },
    cutF: { storage: "array<vec4f>" },
    cutU: { storage: "array<vec4u>" },
    // the static tables packed (WebGPU guarantees only 8 storage buffers per stage): segIdx = an 8-word
    // header of offsets, then segStart, segCuts, probeStart, probeC; segFlt = probeW, srcSum, segX (vec4)
    segIdx: { storage: "array<u32>" },
    segFlt: { storage: "array<f32>" },
    seg: { storage: "array<vec4f>", access: "read_write" },
    diag: { storage: "array<vec4f>", access: "read_write" },
  },
  preamble: /* wgsl */ `
var<workgroup> red: array<vec4f, ${SEG_WG}>;
fn treeSum(l: u32, v: vec4f) -> vec4f {
  red[l] = v;
  workgroupBarrier();
  for (var s = ${SEG_WG / 2}u; s > 0u; s = s >> 1u) {
    if (l < s) { red[l] = red[l] + red[l + s]; }
    workgroupBarrier();
  }
  return red[0];
}`,
  body: /* wgsl */ `
let g = wid.x;
if (g >= P.nSeg) { return; }
let a = seg[2u * g];
let st = seg[2u * g + 1u];
let rhoS = select(0.0, st.x, a.z > 0.5);
var acc = vec4f(0.0);
let oS = segIdx[0]; let oC = segIdx[1]; let oPS = segIdx[2]; let oPC = segIdx[3]; let oSum = segIdx[4]; let oX = segIdx[5];
let sx = vec4f(segFlt[oX + 4u * g], segFlt[oX + 4u * g + 1u], segFlt[oX + 4u * g + 2u], segFlt[oX + 4u * g + 3u]);
for (var m = segIdx[oS + g] + lid.x; m < segIdx[oS + g + 1u]; m += ${SEG_WG}u) {
  let j = segIdx[oC + m];
  let f = cutF[j];
  let c = cutU[j].x;
  let ve = P.potScale * f.z;
  let en = (ve - phi[c]) / f.x;          // field component pointing out of the electrode
  let wn = -P.s * P.mu * en;              // ion velocity into the electrode
  acc += vec4f(f.y * en, f.y * max(-wn, 0.0) * rhoS, f.y * max(wn, 0.0) * rho[c], 0.0);
}
// probes act on phi, or (reciprocity segments, segX.x = 1) on the signed space charge
let onRho = sx.x > 0.5;
for (var m = segIdx[oPS + g] + lid.x; m < segIdx[oPS + g + 1u]; m += ${SEG_WG}u) {
  let c = segIdx[oPC + m];
  acc.w += segFlt[m] * select(phi[c], P.s * rho[c], onRho);
}
var S = treeSum(lid.x, acc);
if (lid.x != 0u) { return; }
if (a.z > 1.5) { S.y = rhoS * segFlt[oSum + g]; }
let eSeg = S.x / a.x;
// sub-grid gain g_k > 0: on the probe; < 0: on the segment's own Gauss charge (|g_k| eSeg); 0: resolved
var eK = select(select(eSeg, -st.w * eSeg, st.w < 0.0), st.w * S.w, st.w > 0.0);
// reciprocity: E0 V (per unit potential scale in segX.y) + sum W s rho + c_near s I
if (onRho) { eK = P.potScale * sx.y + S.w + P.s * sx.z * S.y; }
var ratio = 0.0;
if (a.z > 0.5) {
  ratio = P.s * eK / a.y;
  if (P.update == 1u && a.w > 0.5 && rhoS > 0.0) {
    // Rprop on log(rho_s): the step grows while the sign of (ratio - 1) holds, halves when it flips
    let sg = sign(ratio - 1.0);
    var gain = st.y;
    if (sg * st.z < 0.0) { gain = max(gain * 0.5, 0.02); } else if (sg * st.z > 0.0) { gain = min(gain * 1.3, P.gainMax); }
    let step = clamp(gain * log(max(ratio, 1e-6)), -P.stepClip, P.stepClip);
    seg[2u * g + 1u] = vec4f(max(rhoS * exp(step), 1e-30), gain, sg, st.w);
  }
}
diag[2u * g] = vec4f(eK, S.y, S.z, ratio);
diag[2u * g + 1u] = vec4f(eSeg, S.w, 0.0, 0.0);`,
} as const;

/** One Jacobi sweep of the steady ion continuity: rhoOut = (inflow) / (outflow coefficient). */
const SWEEP = {
  label: "solver3d/ions/sweep",
  workgroupSize: WG,
  bindings: {
    ...P_BINDING,
    // packed static tables (8 storage buffers per stage): swFlt = coef (vec4 per cell), wmul, srcW;
    // swIdx = cutStart (n + 1), srcSeg (bitcast i32); a cut's segment index rides in cutF.w (bitcast u32)
    swFlt: { storage: "array<f32>" },
    phi: { storage: "array<f32>" },
    rhoIn: { storage: "array<f32>" },
    ug: { storage: "array<f32>" },
    swIdx: { storage: "array<u32>" },
    cutF: { storage: "array<vec4f>" },
    seg: { storage: "array<vec4f>" },
    rhoOut: { storage: "array<f32>", access: "read_write" },
  },
  preamble: INDEX,
  body: /* wgsl */ `
if (index >= P.n) { return; }
let c = index;
if (swFlt[4u * c + 3u] <= 0.0) { rhoOut[c] = 0.0; return; }
let p = ijk(c);
let pc = phi[c];
var dg = P.kLoss * P.h * P.h * P.hz;
var inflow = 0.0;
// six regular faces: (neighbour, open, area, distance, gas velocity along the outward direction)
for (var f = 0u; f < 6u; f++) {
  let ax = f / 2u;
  let up = (f & 1u) == 1u;
  var o = vec3i(0, 0, 0);
  o[ax] = select(-1, 1, up);
  let q = at(p.x + o.x, p.y + o.y, p.z + o.z);
  let owner = select(c, q, up);            // the cell whose lower face this is
  if (swFlt[4u * owner + ax] <= 0.0) { continue; }
  let d = select(P.h, P.hz, ax == 2u);
  let area = select(P.h * P.hz, P.h * P.h, ax == 2u);
  var w = P.s * P.mu * (pc - phi[q]) / d;
  if (P.hasU == 1u) { w += select(-1.0, 1.0, up) * ug[3u * owner + ax]; }
  let dd = P.D * area / d;
  // drift flux rho_up w A wmul_up (wmul: the sub-grid edge cells' drift boost, 1 elsewhere)
  dg += max(w, 0.0) * area * swFlt[4u * P.n + c] + dd;
  inflow += (max(-w, 0.0) * area * swFlt[4u * P.n + q] + dd) * rhoIn[q];
}
for (var m = swIdx[c]; m < swIdx[c + 1u]; m++) {
  let fc = cutF[m];
  let u = vec2u(0u, bitcast<u32>(fc.w));
  let wn = P.s * P.mu * (pc - P.potScale * fc.z) / fc.x;   // into the electrode
  if (wn > 0.0) {
    dg += wn * fc.y;
  } else {
    let sa = seg[2u * u.y];
    if (sa.z > 0.5 && sa.z < 1.5) { inflow += -wn * fc.y * seg[2u * u.y + 1u].x; }
  }
}
let sq = bitcast<i32>(swIdx[P.n + 1u + c]);
if (sq >= 0) { inflow += swFlt[5u * P.n + c] * seg[2u * u32(sq) + 1u].x; }
rhoOut[c] = select(rhoIn[c], inflow / dg, dg > 0.0);`,
} as const;

export interface EmitterSpec {
  /** Index into sys.electrodes. */
  electrode: number;
  /** Onset field (V/m), e.g. Peek's for the emitter's curvature. */
  onsetField: number;
  /** Split into segments: index in [0, segments) of the crossing point (x, y, z). Default: one segment. */
  segments?: number;
  segmentOf?: (x: number, y: number, z: number) => number;
  /** Exact surface area of each segment (m^2), when known; default: the coarea estimate. */
  segmentArea?: (segment: number) => number;
  /** Sub-grid edge (see the header): the resolved Laplace edge field per unit electrode potential
   * (V/m per V, from the axisymmetric solver) and, per segment, the probe functional M_k = sum w phi
   * (`discEdgeProbes`). Segments without a probe never emit. */
  subgrid?: {
    laplaceEdgeField: number;
    probes: Map<number, { cells: number[]; weights: number[] }>;
    /** Drift-velocity multiplier on the faces out of the gas cells of the probed segments' cut links:
     * the unresolved edge's true field there is several times the resolved one, so without it the
     * injected ions crawl out of the edge cell and their space charge piles up (default 1). */
    edgeDriftBoost?: number;
    /** The resolved measure M_k: "probe" (default; `probes`) or "gauss" (the segment's own charge, Gauss
     * over its cut links: exact on the grid and blind to the ion space charge outside the electrode;
     * every segment of the emitter is then calibrated and may emit -- only those with an emission volume
     * when `emitCells` is given). */
    measure?: "probe" | "gauss" | "reciprocity";
    /** Reciprocity only: per probed segment, the near-tip coefficient c_near (V/m per A of the segment's
     * emitted current; negative), the tip field the grid's missing near-tip charge removes. */
    nearCoef?: Map<number, number>;
    /** Emission volume per probed segment (local index -> gas cells and weights); without one the
     * segment injects through its cut links. Weights set only the split between the cells (the
     * Kaptsov update scales rho_s). */
    emitCells?: Map<number, { cells: number[]; weights: number[] }>;
  };
}

/** The sub-grid Kaptsov disc edge (docs/solver3d.md section 13): `segments` azimuthal edge segments plus
 * one face segment (r < rd - band h), probes on the mid-plane at rd + max(probeD, 2h), injection into the
 * emission volume (the two cell layers straddling the mid-plane, rd <= r < rd + emitW h; emitW 0: through
 * the cut links). `laplaceEdgeField`: the resolved edge's Laplace apex field per volt (axisymmetric). */
export function discEdgeEmitter(sys: ElectroSystem, o: {
  electrode: number; z0: number; rd: number; onsetField: number; laplaceEdgeField: number;
  segments?: number; band?: number; probeD?: number; emitW?: number;
}): EmitterSpec {
  const g = sys.geom;
  const nSeg = o.segments ?? 36;
  const segOfAngle = (th: number) => Math.min(nSeg - 1, Math.floor(((th + Math.PI) / (2 * Math.PI)) * nSeg));
  const bandR = o.rd - (o.band ?? 2) * g.h;
  const probes = discEdgeProbes(sys, o.z0, o.rd, Math.max(o.probeD ?? 3e-3, 2 * g.h), segOfAngle);
  const emitW = o.emitW ?? 2;
  const emitCells = new Map<number, { cells: number[]; weights: number[] }>();
  if (emitW > 0) {
    const k0 = Math.round((o.z0 - g.origin[2]) / g.hz);
    for (const k of [k0 - 1, k0]) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const x = g.origin[0] + (i + 0.5) * g.h, y = g.origin[1] + (j + 0.5) * g.h, r = Math.hypot(x, y);
      if (r < o.rd || r >= o.rd + emitW * g.h) continue;
      const c = i + g.nx * (j + g.ny * ((k + g.nz) % g.nz));
      if (!sys.gas[c]) continue;
      const q = segOfAngle(Math.atan2(y, x));
      if (!emitCells.has(q)) emitCells.set(q, { cells: [], weights: [] });
      emitCells.get(q)!.cells.push(c);
      emitCells.get(q)!.weights.push(1);
    }
  }
  return {
    electrode: o.electrode, onsetField: o.onsetField, segments: nSeg + 1,
    segmentOf: (x, y) => (Math.hypot(x, y) < bandR ? nSeg : segOfAngle(Math.atan2(y, x))),
    subgrid: { laplaceEdgeField: o.laplaceEdgeField, probes, emitCells: emitW > 0 ? emitCells : undefined },
  };
}

/** Probes for a disc's sub-grid edge: the radial field -d phi/dr on the mid-plane z0 at r = rd + d,
 * from trilinear phi (centred difference over +-h/4), at points every ~h/2 along the circle, averaged
 * per segment (`segmentOfAngle`, angle in [-pi, pi)). Every stencil cell must be gas. */
export function discEdgeProbes(sys: ElectroSystem, z0: number, rd: number, d: number, segmentOfAngle: (theta: number) => number): Map<number, { cells: number[]; weights: number[] }> {
  const { nx, ny, nz, h, hz, origin } = sys.geom;
  const r = rd + d;
  const nPts = 8 * Math.ceil((2 * Math.PI * r) / (0.5 * h) / 8);
  const acc = new Map<number, Map<number, number>>();
  const count = new Map<number, number>();
  const addTri = (m: Map<number, number>, x: number, y: number, z: number, w: number) => {
    const fx = (x - origin[0]) / h - 0.5, fy = (y - origin[1]) / h - 0.5, fz = (z - origin[2]) / hz - 0.5;
    const i0 = Math.floor(fx), j0 = Math.floor(fy), k0 = Math.floor(fz);
    const tx = fx - i0, ty = fy - j0, tz = fz - k0;
    for (let dk = 0; dk < 2; dk++) for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
      const c = ((i0 + di + nx) % nx) + nx * (((j0 + dj + ny) % ny) + ny * ((k0 + dk + nz) % nz));
      const wt = w * (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
      if (wt === 0) continue;
      if (!sys.gas[c]) throw new Error("discEdgeProbes: probe stencil touches a non-gas cell (move the probe out)");
      m.set(c, (m.get(c) ?? 0) + wt);
    }
  };
  const dl = 0.25 * h;
  for (let p = 0; p < nPts; p++) {
    const th = -Math.PI + ((p + 0.5) * 2 * Math.PI) / nPts;
    const q = segmentOfAngle(th);
    if (!acc.has(q)) { acc.set(q, new Map()); count.set(q, 0); }
    const m = acc.get(q)!;
    const cx = Math.cos(th), cy = Math.sin(th);
    // E_r = (phi(r - dl) - phi(r + dl)) / (2 dl)
    addTri(m, (r - dl) * cx, (r - dl) * cy, z0, 1 / (2 * dl));
    addTri(m, (r + dl) * cx, (r + dl) * cy, z0, -1 / (2 * dl));
    count.set(q, count.get(q)! + 1);
  }
  const out = new Map<number, { cells: number[]; weights: number[] }>();
  for (const [q, m] of acc) {
    const nq = count.get(q)!;
    out.set(q, { cells: [...m.keys()], weights: [...m.values()].map((w) => w / nq) });
  }
  return out;
}

export interface IonOptions {
  mobility: number;
  /** Ion polarity, the sign of the emitter's potential relative to the collector. */
  polarity: 1 | -1;
  emitters: EmitterSpec[];
  /** Ion diffusivity (m^2/s); default 0 (the drift-only Kaptsov references). */
  diffusivity?: number;
  /** Ion loss rate (1/s, uniform), e.g. to particle charging. */
  kLoss?: number;
  /** Rprop step clip on log(rho_s) and the maximum gain. */
  stepClip?: number;
  gainMax?: number;
  poisson?: { tol: number; maxIter: number; preSmooth: number; coarsestSweeps: number };
  /** Under-relaxation of rho between outer iterations, 0 < relax <= 1 (default 1: none). The outer
   * iteration (potential from rho, then the steady transport in that potential) is a Gummel iteration;
   * where the space charge dominates the local field (a sub-grid point emitter's injection volume)
   * it falls into a period-2 cycle that relaxation removes. */
  relax?: number;
}

export interface SegmentState {
  electrode: number;
  emits: boolean;
  area: number;
  onsetField: number;
  rhoS: number;
  /** The field Kaptsov holds at onset: the sub-grid edge field g_k M_k, or the resolved Gauss surface field. */
  field: number;
  /** The resolved Gauss surface field and the sub-grid probe M_k (0 without one). */
  gauss: number;
  probe: number;
  /** Sub-grid gain g_k (0: resolved). */
  subgridGain: number;
  /** The Kaptsov update's current step gain. */
  rpropGain: number;
  ratio: number;
  emitted: number;
  collected: number;
}

export interface IonSolveResult {
  converged: boolean;
  outer: number;
  /** Per electrode (A, in the periodic cell): emitted and collected current. */
  emitted: number[];
  collected: number[];
  segments: SegmentState[];
  history: { outer: number; current: number; maxErr: number; balance: number }[];
  ms: number;
}

/** GPU corona ions + potential on an electrostatics system. */
export class IonCorona {
  /** The potential, potScale phi_L + phi_q. */
  readonly phi: GPUBuffer;
  /** The unit-potential Laplace solution and the space-charge part (grounded electrodes). */
  readonly phiL: GPUBuffer;
  readonly phiQ: GPUBuffer;
  readonly rho: GPUBuffer;
  /** Signed external space charge (C/m^3, per cell) -- particles; zero unless written. */
  readonly rhoExt: GPUBuffer;
  /** Optional gas velocity on the MAC faces, 3 per cell (u, v, w at the lower x, y, z faces). */
  readonly ug: GPUBuffer;
  readonly poisson: PeriodicPoisson;
  readonly nSeg: number;
  readonly segMeta: { electrode: number; emits: boolean; area: number; onsetField: number; subgrid: boolean; hasProbe: boolean }[];
  /** Sub-grid gains g_k per segment (0: resolved), set by `start`. */
  readonly gains: Float32Array;
  /** 1 for segments that inject into an emission volume. */
  readonly volumeSeg: Uint8Array;
  private readonly owned: GPUBuffer[] = [];
  private readonly rho2: GPUBuffer;
  private readonly segBuf: GPUBuffer;
  private readonly diagBuf: GPUBuffer;
  private readonly k: { rhs: BoundSpecKernel; combine: BoundSpecKernel; segment: BoundSpecKernel; segmentRead: BoundSpecKernel; sweepA: BoundSpecKernel; sweepB: BoundSpecKernel };
  private readonly params: { update: GPUBuffer; noUpdate: GPUBuffer };
  private readonly uniformOf: (vals: Record<string, number>) => GPUBuffer;
  private readonly n: number;
  private potScale = 1;
  private readonly coef: GPUBuffer;
  private relaxK?: { save: BoundSpecKernel; blend: BoundSpecKernel };
  private flow?: { pull: [BoundSpecKernel, BoundSpecKernel]; force: BoundSpecKernel; add: BoundSpecKernel; fParams: GPUBuffer };
  /** The Coulomb force per unit gas mass on the lower faces (vec4 per cell, m/s^2), after encodeForce. */
  readonly force: GPUBuffer;

  constructor(
    private readonly device: GPUDevice,
    readonly sys: ElectroSystem,
    readonly options: IonOptions,
  ) {
    const g = sys.geom;
    const n = g.nx * g.ny * g.nz;
    this.n = n;
    const buf = (bytes: number, label: string) => {
      const b = createStorageBuffer(device, Math.max(16, bytes), 0, label);
      this.owned.push(b);
      return b;
    };
    const upload = (data: ArrayBufferView & { byteLength: number }, label: string) => {
      const b = buf(data.byteLength, label);
      device.queue.writeBuffer(b, 0, data as unknown as Float32Array<ArrayBuffer>);
      return b;
    };

    // Segments: one per non-emitting electrode, `segments` per emitter.
    const emitterOf = new Map(options.emitters.map((e) => [e.electrode, e]));
    const segBase: number[] = [];
    const segMeta: IonCorona["segMeta"] = [];
    sys.electrodes.forEach((_, e) => {
      segBase.push(segMeta.length);
      const em = emitterOf.get(e);
      const count = em?.segments ?? 1;
      for (let q = 0; q < count; q++) segMeta.push({ electrode: e, emits: !!em, area: 0, onsetField: em ? em.onsetField : 0, subgrid: !!em?.subgrid, hasProbe: em?.subgrid?.measure === "gauss" ? (em.subgrid.emitCells?.has(q) ?? true) : !!em?.subgrid?.probes.has(q) });
    });
    this.nSeg = segMeta.length;
    this.segMeta = segMeta;
    this.gains = new Float32Array(this.nSeg);
    // Sub-grid probes in CSR by segment.
    const probeStart = new Uint32Array(this.nSeg + 1);
    const pc: number[] = [], pw: number[] = [];
    for (let q = 0; q < this.nSeg; q++) {
      const m = segMeta[q]!;
      const pr = m.hasProbe && emitterOf.get(m.electrode)!.subgrid!.measure !== "gauss" ? emitterOf.get(m.electrode)!.subgrid!.probes.get(q - segBase[m.electrode]!) : undefined;
      if (pr) for (let i = 0; i < pr.cells.length; i++) { pc.push(pr.cells[i]!); pw.push(pr.weights[i]!); }
      probeStart[q + 1] = pc.length;
    }

    // Cut links in CSR by cell, with the crossing point, the electrode's normal there and the segment.
    const C = sys.cuts;
    const order = Array.from({ length: C.count }, (_, m) => m).sort((a, b) => C.cell[a]! - C.cell[b]!);
    const cutStart = new Uint32Array(n + 1);
    for (let m = 0; m < C.count; m++) cutStart[C.cell[m]! + 1] = cutStart[C.cell[m]! + 1]! + 1;
    for (let c = 0; c < n; c++) cutStart[c + 1] = cutStart[c + 1]! + cutStart[c]!;
    const cutF = new Float32Array(4 * C.count);
    const cutU = new Uint32Array(4 * C.count);
    const segOfCut = new Int32Array(C.count);
    const linkCos = new Float32Array(C.count);
    const { nx, ny, h, hz, origin } = g;
    for (let r = 0; r < C.count; r++) {
      const m = order[r]!;
      const c = C.cell[m]!;
      const e = C.electrode[m]!;
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      const ax = C.axis[m]!, sg = C.sign[m]!;
      const p = [origin[0] + (i + 0.5) * h, origin[1] + (j + 0.5) * h, origin[2] + (k + 0.5) * hz];
      p[ax]! += sg * C.dist[m]!;
      const sdf = sys.electrodes[e]!.sdf;
      const eps = 1e-4 * h;
      const gr = [0, 1, 2].map((a) => {
        const lo = [...p], hi = [...p];
        lo[a]! -= eps;
        hi[a]! += eps;
        return (sdf(hi[0]!, hi[1]!, hi[2]!) - sdf(lo[0]!, lo[1]!, lo[2]!)) / (2 * eps);
      });
      const gn = Math.hypot(gr[0]!, gr[1]!, gr[2]!) || 1;
      const em = emitterOf.get(e);
      const local = em?.segmentOf ? Math.min(Math.max(em.segmentOf(p[0]!, p[1]!, p[2]!) | 0, 0), (em.segments ?? 1) - 1) : 0;
      const sgi = segBase[e]! + local;
      segOfCut[r] = sgi;
      linkCos[r] = Math.abs(gr[ax]! / gn);
      cutF.set([C.dist[m]!, C.area[m]!, sys.electrodes[e]!.potential, 0], 4 * r);
      cutU.set([c, sgi, ax, sg > 0 ? 1 : 0], 4 * r);
    }
    // True surface area of every emitter segment, by the coarea formula with a smoothed delta,
    // A = sum over cells of delta_eps(sdf) h^2 hz (eps = 1.5 h, cosine kernel): second-order for an
    // exact signed distance. (Summing the cut links' A |n_axis| is consistent too, but it is a
    // midpoint rule with a singular weight at tangency: +-1% on a 5 mm rod at 6-19 cells across,
    // which moved the onset voltage, and the corona current ~5x that.) Cells go to the segment of
    // their closest surface point.
    for (const em of options.emitters) {
      const sdf = sys.electrodes[em.electrode]!.sdf;
      const ep = 1.5 * Math.max(h, hz);
      const dv = h * h * hz;
      for (let k = 0; k < g.nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const x = origin[0] + (i + 0.5) * h, y = origin[1] + (j + 0.5) * h, z = origin[2] + (k + 0.5) * hz;
        const d = sdf(x, y, z);
        if (Math.abs(d) >= ep) continue;
        let local = 0;
        if (em.segmentOf) {
          const e = 1e-4 * h;
          const gx = (sdf(x + e, y, z) - sdf(x - e, y, z)) / (2 * e), gy = (sdf(x, y + e, z) - sdf(x, y - e, z)) / (2 * e), gz = (sdf(x, y, z + e) - sdf(x, y, z - e)) / (2 * e);
          const gl = Math.hypot(gx, gy, gz) || 1;
          local = Math.min(Math.max(em.segmentOf(x - (d * gx) / gl, y - (d * gy) / gl, z - (d * gz) / gl) | 0, 0), (em.segments ?? 1) - 1);
        }
        segMeta[segBase[em.electrode]! + local]!.area += ((1 + Math.cos((Math.PI * d) / ep)) / (2 * ep)) * dv;
      }
      if (em.segmentArea) for (let q = 0; q < (em.segments ?? 1); q++) segMeta[segBase[em.electrode]! + q]!.area = em.segmentArea(q);
    }
    // Non-emitting electrodes: their mean field is only a diagnostic; the link estimate will do.
    for (let r = 0; r < C.count; r++) {
      const sg = segMeta[segOfCut[r]!]!;
      if (!sg.emits) sg.area += cutF[4 * r + 1]! * linkCos[r]!;
    }
    const segStart = new Uint32Array(this.nSeg + 1);
    for (let r = 0; r < C.count; r++) segStart[segOfCut[r]! + 1] = segStart[segOfCut[r]! + 1]! + 1;
    for (let q = 0; q < this.nSeg; q++) segStart[q + 1] = segStart[q + 1]! + segStart[q]!;
    const fill = segStart.slice(0, this.nSeg);
    const segCuts = new Uint32Array(C.count);
    for (let r = 0; r < C.count; r++) segCuts[fill[segOfCut[r]!]!++] = r;

    const wmul = new Float32Array(n).fill(1);
    for (let r = 0; r < C.count; r++) {
      const m = segMeta[segOfCut[r]!]!;
      const boost = m.hasProbe ? emitterOf.get(m.electrode)!.subgrid!.edgeDriftBoost ?? 1 : 1;
      if (boost !== 1) wmul[cutU[4 * r]!] = boost;
    }
    // Emission volumes: cell -> segment and weight (units: m^3/s per (C/m^3) of rho_s, i.e. a flux
    // area times a speed: weight * mu * E_on * h * hz, so rho_s keeps the scale of a surface density).
    const srcSeg = new Int32Array(n).fill(-1);
    const srcW = new Float32Array(n);
    const srcSum = new Float32Array(this.nSeg);
    const volumeSeg = new Uint8Array(this.nSeg);
    for (const em of options.emitters) {
      if (!em.subgrid?.emitCells) continue;
      for (const [local, ec] of em.subgrid.emitCells) {
        const q = segBase[em.electrode]! + local;
        if (!segMeta[q]?.hasProbe) continue;
        volumeSeg[q] = 1;
        const tot = ec.weights.reduce((a, b) => a + b, 0) || 1;
        ec.cells.forEach((c, i) => {
          if (!sys.gas[c]) throw new Error("emitCells: not a gas cell");
          if (srcSeg[c]! >= 0 && srcSeg[c] !== q) throw new Error("emitCells: a cell in two segments");
          srcSeg[c] = q;
          srcW[c] = srcW[c]! + (ec.weights[i]! / tot) * options.mobility * em.onsetField * g.h * g.hz;
        });
      }
    }
    for (let c = 0; c < n; c++) if (srcSeg[c]! >= 0) srcSum[srcSeg[c]!] = srcSum[srcSeg[c]!]! + srcW[c]!;
    this.volumeSeg = volumeSeg;
    // reciprocity segments: (1, E0 * V_e, c_near, 0)
    const segX = new Float32Array(4 * this.nSeg);
    segMeta.forEach((m, q) => {
      const em = emitterOf.get(m.electrode);
      if (!m.hasProbe || em?.subgrid?.measure !== "reciprocity") return;
      const local = q - segBase[m.electrode]!;
      segX.set([1, em.subgrid.laplaceEdgeField * sys.electrodes[m.electrode]!.potential, em.subgrid.nearCoef?.get(local) ?? 0, 0], 4 * q);
    });
    const coef = upload(sys.hierarchy[0]!.coef, "ions/coef");
    this.coef = coef;
    // the sweep reads a cut's segment from cutF.w (bitcast), so it need not bind cutU
    new Uint32Array(cutF.buffer).forEach((_, i, a) => { if (i % 4 === 3) a[i] = cutU[i - 2]!; });
    const cutFB = upload(cutF, "ions/cutF");
    const cutUB = upload(cutU, "ions/cutU");
    this.phi = buf(4 * n, "ions/phi");
    this.phiL = buf(4 * n, "ions/phiL");
    this.phiQ = buf(4 * n, "ions/phiQ");
    this.rho = buf(4 * n, "ions/rho");
    this.rho2 = buf(4 * n, "ions/rho2");
    this.rhoExt = buf(4 * n, "ions/rhoExt");
    this.ug = buf(12 * n, "ions/ug");
    this.force = buf(16 * n, "ions/force");
    const b = buf(4 * n, "ions/b");
    this.segBuf = buf(32 * this.nSeg, "ions/seg");
    this.diagBuf = buf(32 * this.nSeg, "ions/diag");
    // packed tables for the segment and sweep kernels (see their bindings)
    const ns1 = this.nSeg + 1, npb = pc.length;
    const segIdx = new Uint32Array(8 + ns1 + segCuts.length + ns1 + npb);
    const oS = 8, oC = oS + ns1, oPS = oC + segCuts.length, oPC = oPS + ns1;
    segIdx.set([oS, oC, oPS, oPC, npb, npb + this.nSeg, 0, 0]);
    segIdx.set(segStart, oS); segIdx.set(segCuts, oC); segIdx.set(probeStart, oPS); segIdx.set(pc, oPC);
    const segFlt = new Float32Array(npb + this.nSeg + 4 * this.nSeg);
    segFlt.set(pw, 0); segFlt.set(srcSum, npb); segFlt.set(segX, npb + this.nSeg);
    const segIdxB = upload(segIdx, "ions/segIdx"), segFltB = upload(segFlt, "ions/segFlt");
    const swFlt = new Float32Array(6 * n);
    swFlt.set(sys.hierarchy[0]!.coef, 0); swFlt.set(wmul, 4 * n); swFlt.set(srcW, 5 * n);
    const swIdx = new Uint32Array(2 * n + 1);
    swIdx.set(cutStart, 0); swIdx.set(new Uint32Array(srcSeg.buffer, srcSeg.byteOffset, n), n + 1);
    const swFltB = upload(swFlt, "ions/swFlt"), swIdxB = upload(swIdx, "ions/swIdx");
    this.writeSegments(segMeta.map(() => ({ rhoS: 0, candidate: false })));

    this.poisson = new PeriodicPoisson(device, sys.hierarchy, this.phiQ, b, options.poisson ?? { tol: 1e-6, maxIter: 40, preSmooth: 2, coarsestSweeps: 64 });
    // phi_L: the same solver on the boundary terms at unit potential, then moved out of phi_q.
    device.queue.writeBuffer(b, 0, electroRhs(sys) as Float32Array<ArrayBuffer>);
    {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      this.poisson.encode(pass, 400);
      pass.end();
      enc.copyBufferToBuffer(this.phiQ, 0, this.phiL, 0, 4 * n);
      enc.clearBuffer(this.phiQ);
      enc.clearBuffer(b);
      device.queue.submit([enc.finish()]);
    }

    const kRhs = defineKernel(device, RHS);
    const kComb = defineKernel(device, COMBINE);
    const kSeg = defineKernel(device, SEGMENT);
    const kSweep = defineKernel(device, SWEEP);
    this.uniformOf = (vals) => {
      const u = kRhs.createUniform("P", {
        nx: g.nx, ny: g.ny, nz: g.nz, n, nSeg: this.nSeg, update: 0, hasU: 0, pad: 0,
        s: options.polarity, mu: options.mobility, D: options.diffusivity ?? 0, h: g.h, hz: g.hz, potScale: this.potScale, invEps0: 1 / EPS0,
        kLoss: options.kLoss ?? 0, stepClip: options.stepClip ?? 0.7, gainMax: options.gainMax ?? 30, ...vals,
      });
      this.owned.push(u);
      return u;
    };
    this.params = { update: this.uniformOf({ update: 1 }), noUpdate: this.uniformOf({ update: 0 }) };
    const u1 = this.params.update, u0 = this.params.noUpdate;
    const segRes = { phi: this.phi, rho: this.rho, cutF: cutFB, cutU: cutUB, segIdx: segIdxB, segFlt: segFltB, seg: this.segBuf, diag: this.diagBuf };
    const sweepRes = { swFlt: swFltB, phi: this.phi, ug: this.ug, swIdx: swIdxB, cutF: cutFB, seg: this.segBuf };
    const relax = options.relax ?? 1;
    if (relax < 1) {
      const rhoPrev = buf(4 * n, "ions/rhoPrev");
      const relaxW = upload(new Float32Array([relax, 0, 0, 0]), "ions/relaxW");
      const kSave = defineKernel(device, SAVE), kBlend = defineKernel(device, BLEND);
      this.relaxK = {
        save: kSave.bind({ P: u0, rho: this.rho, rhoPrev } as never, "ions/save") as BoundSpecKernel,
        blend: kBlend.bind({ P: u0, relaxW, rhoPrev, rho: this.rho } as never, "ions/blend") as BoundSpecKernel,
      };
    }
    this.k = {
      rhs: kRhs.bind({ P: u0, coef, rho: this.rho, rhoExt: this.rhoExt, b } as never, "ions/rhs") as BoundSpecKernel,
      combine: kComb.bind({ P: u0, phiL: this.phiL, phiQ: this.phiQ, phi: this.phi } as never, "ions/combine") as BoundSpecKernel,
      segment: kSeg.bind({ P: u1, ...segRes } as never, "ions/segment") as BoundSpecKernel,
      segmentRead: kSeg.bind({ P: u0, ...segRes } as never, "ions/segment-read") as BoundSpecKernel,
      sweepA: kSweep.bind({ P: u0, ...sweepRes, rhoIn: this.rho, rhoOut: this.rho2 } as never, "ions/sweepA") as BoundSpecKernel,
      sweepB: kSweep.bind({ P: u0, ...sweepRes, rhoIn: this.rho2, rhoOut: this.rho } as never, "ions/sweepB") as BoundSpecKernel,
    };
  }

  private writeSegments(state: { rhoS: number; candidate: boolean }[]): void {
    const a = new Float32Array(8 * this.nSeg);
    this.segMeta.forEach((m, q) => {
      a.set([m.area, m.onsetField || 1, m.emits ? (this.volumeSeg[q] ? 2 : 1) : 0, state[q]!.candidate ? 1 : 0], 8 * q);
      a.set([state[q]!.rhoS, 1, 0, this.gains[q]!], 8 * q + 4);
    });
    this.device.queue.writeBuffer(this.segBuf, 0, a);
  }

  /** Scales every electrode potential (voltage continuation, or an I-V sweep without rebuilding). */
  setPotentialScale(f: number): void {
    this.potScale = f;
    for (const u of [this.params.update, this.params.noUpdate]) {
      // potScale is field 13 (8 u32 + mu, s, D, h, hz before it: s=8, mu=9, D=10, h=11, hz=12, potScale=13)
      this.device.queue.writeBuffer(u, 13 * 4, new Float32Array([f]));
    }
  }

  /** Flow coupling: binds the flow solver's ping-pong MAC velocity buffers and its force buffer fsrc (both vec4 per
   * cell on the same grid), and switches the gas velocity into the ion drift. `overwrite`: fsrc = force
   * (nothing else writes fsrc), else fsrc += force. */
  bindFlow(vel: readonly [GPUBuffer, GPUBuffer], fsrc: GPUBuffer, rhoAir: number, overwrite = false): void {
    const fParams = createStorageBuffer(this.device, 16, 0, "ions/fParams");
    this.owned.push(fParams);
    this.device.queue.writeBuffer(fParams, 0, new Float32Array([1 / rhoAir, overwrite ? 1 : 0, 0, 0]));
    const u0 = this.params.noUpdate;
    const kPull = defineKernel(this.device, PULL_U), kForce = defineKernel(this.device, FORCE), kAdd = defineKernel(this.device, ADD_FORCE);
    this.flow = {
      pull: [0, 1].map((a) => kPull.bind({ P: u0, vel: vel[a]!, ug: this.ug } as never, `ions/pull-u.${a}`) as BoundSpecKernel) as [BoundSpecKernel, BoundSpecKernel],
      force: kForce.bind({ P: u0, coef: this.coef, phi: this.phi, rho: this.rho, rhoExt: this.rhoExt, fParams, force: this.force } as never, "ions/force") as BoundSpecKernel,
      add: kAdd.bind({ P: u0, fParams, force: this.force, fsrc } as never, "ions/add-force") as BoundSpecKernel,
      fParams,
    };
    for (const u of [this.params.update, this.params.noUpdate]) this.device.queue.writeBuffer(u, 6 * 4, new Uint32Array([1]));
  }

  /** Flow coupling: copies the current gas velocity (vel[cur]) into the ion drift. */
  encodePullVelocity(pass: GPUComputePassEncoder, cur: 0 | 1): void {
    this.flow!.pull[cur].runLinear(pass, this.n);
  }

  /** Flow coupling: the Coulomb force from the current phi and rho into `force`. */
  encodeForce(pass: GPUComputePassEncoder): void {
    this.flow!.force.runLinear(pass, this.n);
  }

  /** Flow coupling: fsrc += force (or = force; once per flow step, after the spray's gather). */
  encodeAddForce(pass: GPUComputePassEncoder): void {
    this.flow!.add.runLinear(pass, this.n);
  }

  /** Encodes `outer` outer iterations (rhs, MGPCG, segments + Kaptsov, `sweeps` transport sweeps). */
  encode(pass: GPUComputePassEncoder, outer: number, sweeps: number, poissonIters?: number, updateKaptsov = true): void {
    const half = Math.ceil(sweeps / 2);
    for (let it = 0; it < outer; it++) {
      this.k.rhs.runLinear(pass, this.n);
      this.poisson.encode(pass, poissonIters);
      this.k.combine.runLinear(pass, this.n);
      (updateKaptsov ? this.k.segment : this.k.segmentRead).run(pass, this.nSeg);
      if (this.relaxK && half > 0) this.relaxK.save.runLinear(pass, this.n);
      for (let s = 0; s < half; s++) {
        this.k.sweepA.runLinear(pass, this.n);
        this.k.sweepB.runLinear(pass, this.n);
      }
      if (this.relaxK && half > 0) this.relaxK.blend.runLinear(pass, this.n);
    }
  }

  /** Reads the per-segment state (one small readback). */
  async readSegments(): Promise<SegmentState[]> {
    const [seg, diag] = await readBuffers(this.device, [{ buffer: this.segBuf, byteLength: 32 * this.nSeg }, { buffer: this.diagBuf, byteLength: 32 * this.nSeg }]);
    return this.segMeta.map((m, q) => ({
      electrode: m.electrode, emits: m.emits, area: m.area, onsetField: m.onsetField,
      rhoS: seg![8 * q + 4]!, field: diag![8 * q]!, ratio: diag![8 * q + 3]!, emitted: diag![8 * q + 1]!, collected: diag![8 * q + 2]!,
      gauss: diag![8 * q + 4]!, probe: diag![8 * q + 5]!, subgridGain: seg![8 * q + 7]!, rpropGain: seg![8 * q + 5]!,
    }));
  }

  private submit(f: (pass: GPUComputePassEncoder) => void): void {
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    f(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** The space-charge-free state: solves the Laplace potential (rho = 0), calibrates the sub-grid
   * gains g_k = E_edge^L |V_e| / M_k^L, and arms every emitting segment whose (sub-grid or resolved)
   * field is above onset with rho_s = rhoS0 (the others stay at 0: Kaptsov can only lower the field,
   * so they never emit). */
  async start(rhoS0 = 1e-6): Promise<SegmentState[]> {
    this.device.queue.writeBuffer(this.rho, 0, new Float32Array(this.n));
    this.device.queue.writeBuffer(this.rho2, 0, new Float32Array(this.n));
    this.gains.fill(0);
    this.writeSegments(this.segMeta.map(() => ({ rhoS: 0, candidate: false })));
    this.device.queue.writeBuffer(this.phiQ, 0, new Float32Array(this.n));
    this.submit((pass) => {
      this.k.combine.runLinear(pass, this.n);
      this.k.segmentRead.run(pass, this.nSeg);
    });
    const s0 = await this.readSegments();
    const armed = s0.map((s, q) => {
      const m = this.segMeta[q]!;
      if (!m.subgrid) return s.emits && s.ratio > 1;
      if (!m.hasProbe) return false;
      const em = this.options.emitters.find((e) => e.electrode === m.electrode)!;
      const eL = em.subgrid!.laplaceEdgeField * Math.abs(this.potScale * this.sys.electrodes[m.electrode]!.potential);
      // signed like the probe (the field along the outward normal), so s * g_k M_k / E_on > 0 when emitting
      if (em.subgrid!.measure === "reciprocity") return eL > m.onsetField;
      const gauss = em.subgrid!.measure === "gauss";
      const meas = gauss ? s.gauss : s.probe;
      this.gains[q] = meas !== 0 ? (gauss ? -1 : 1) * (eL / Math.abs(meas)) : 0;
      return eL > m.onsetField && this.gains[q]! !== 0;
    });
    this.writeSegments(s0.map((_, q) => ({ rhoS: armed[q] ? rhoS0 : 0, candidate: armed[q]! })));
    return s0;
  }

  /** Iterates to the steady corona: batches of `batch` outer iterations, converged when every
   * candidate segment that emits is at onset, the emitted and collected currents balance, and the
   * current stopped changing, all within `tol`. */
  async solve(opts: { sweeps: number; batch?: number; maxOuter?: number; tol?: number; poissonIters?: number; warm?: boolean; rhoS0?: number; verbose?: boolean }): Promise<IonSolveResult> {
    const t0 = performance.now();
    const tol = opts.tol ?? 1e-3;
    const batch = opts.batch ?? 10;
    const maxOuter = opts.maxOuter ?? 2000;
    if (!opts.warm) await this.start(opts.rhoS0);
    const history: IonSolveResult["history"] = [];
    let prevI = NaN, outer = 0, converged = false, segs: SegmentState[] = [];
    while (outer < maxOuter) {
      this.submit((pass) => this.encode(pass, batch, opts.sweeps, opts.poissonIters));
      outer += batch;
      // A read-only pass measures the state the last sweeps left (fields and currents consistent).
      this.submit((pass) => this.encode(pass, 1, 0, opts.poissonIters, false));
      segs = await this.readSegments();
      const em = segs.filter((s) => s.emits && s.rhoS > 0);
      const I = segs.reduce((a, s) => a + s.emitted, 0);
      const Ic = segs.reduce((a, s) => a + s.collected, 0);
      const Imax = Math.max(...em.map((s) => s.emitted), 0);
      // complementarity: an active segment at onset, an inactive one (rho_s ~ 0) at or below it
      const maxErr = Math.max(0, ...em.map((s) => (s.emitted > 1e-3 * Imax ? Math.abs(s.ratio - 1) : Math.max(s.ratio - 1, 0))));
      const balance = I > 0 ? Math.abs(I - Ic) / I : 0;
      const dI = I > 0 ? Math.abs(I - prevI) / I : 0;
      history.push({ outer, current: I, maxErr, balance });
      if (opts.verbose) {
        const rs = em.map((s) => s.ratio - 1);
        const gs = em.map((s) => s.rpropGain);
        console.log(`  outer ${outer}: I ${I.toExponential(4)} collected ${Ic.toExponential(4)} maxErr ${maxErr.toExponential(2)} balance ${balance.toExponential(2)} ratio-1 [${Math.min(...rs).toExponential(2)}, ${Math.max(...rs).toExponential(2)}] gain [${Math.min(...gs).toFixed(3)}, ${Math.max(...gs).toFixed(3)}] seg0 rhoS ${em[0]?.rhoS.toExponential(4)} r-1 ${rs[0]?.toExponential(2)}`);
      }
      prevI = I;
      if (maxErr < tol && balance < tol && dI < tol) { converged = true; break; }
      if (!Number.isFinite(I)) break;
    }
    const emitted = this.sys.electrodes.map((_, e) => segs.filter((s) => s.electrode === e).reduce((a, s) => a + s.emitted, 0));
    const collected = this.sys.electrodes.map((_, e) => segs.filter((s) => s.electrode === e).reduce((a, s) => a + s.collected, 0));
    return { converged, outer, emitted, collected, segments: segs, history, ms: performance.now() - t0 };
  }

  /** The potential and the ion density (rho >= 0; the signed density is polarity * rho). */
  async readFields(): Promise<{ phi: Float32Array; rho: Float32Array }> {
    const [phi, rho] = await readBuffers(this.device, [{ buffer: this.phi, byteLength: 4 * this.n }, { buffer: this.rho, byteLength: 4 * this.n }]);
    return { phi: phi!, rho: rho! };
  }

  /** The Poisson solver's last iteration count and convergence flag. */
  async poissonStatus(): Promise<{ iters: number; converged: boolean }> {
    const [sc] = await readBuffers(this.device, [{ buffer: this.poisson.scalars, byteLength: 4 * SC.COUNT }]);
    return { iters: sc![SC.ITER]!, converged: sc![SC.CONV]! > 0 };
  }

  destroy(): void {
    this.poisson.destroy();
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
