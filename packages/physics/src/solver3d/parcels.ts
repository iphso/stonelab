// Lagrangian spray parcels for Solver3D, on the GPU, two-way coupled to the gas.
//
// Each parcel stands for `wt` physical drops of radius a. Per gas step (after the step's three RK
// stages, so the force it leaves acts on the next step):
//   1. the gas velocity at the parcel, trilinear on the MAC grid;
//   2. the self-induced-velocity correction: the gas velocity the drop would see without its OWN
//      disturbance (below), the undisturbed velocity the drag laws are written for;
//   3. drag (Schiller-Naumann, tau_p = rho_l d^2 / (18 mu (1 + 0.15 Re^0.687))) and gravity by the
//      exponential integrator spray_cfd uses (exact for linear drag; stable at dt >> tau_p);
//   4. the impulse the drops gave the gas, -wt m (dv - g dt), deposited trilinearly onto the open
//      MAC nodes (renormalised over the open ones, so it is conserved at walls) as an acceleration
//      (m/s^2) via f32 atomics, then spread by conservative binomial filter passes;
//   5. fates: the wall (SDF < 0), top/bottom (open z), hover (older than tMax).
//
// The self-induced velocity. A drop's force on the gas, -F, spread by the projection kernel (here a
// near-Gaussian of width sigma: trilinear deposit h^2/6 + nFilter binomial passes h^2/2 each +
// trilinear interpolation h^2/6 per axis) disturbs the gas at the drop by the regularised
// Stokeslet's centre value u_d = (2/3) (-F) / (mu (2 pi)^{3/2} sigma) = -0.0423 F / (mu sigma).
// With F = (m / tau)(u - v) = 6 pi mu a f (u - v) this is u_seen = (1 - k) u + k v, k = 0.797 f a / sigma,
// so the undisturbed velocity is u = (u_seen - k v) / (1 - k) (Balachandar, Liu & Lakhote 2019;
// Horwitz & Mani 2016 for the same estimate). Only the drop's own disturbance is removed: the other
// drops of the parcel, and the other parcels, disturb the gas physically. Without it a drop's drag
// depends on sigma / a -- on the grid -- by ~k (13% at h = 2 d). spray_cfd's rings are so large
// against a drop that its k is ~0 (and it takes the cell velocity), so the two solvers agree in the
// limit where they should.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import { atomicAddF32 } from "webgpu-compute-kit";
import { MASK } from "./geometry.js";
import { commonWgsl, FLOW_PARAMS, INTERP_WGSL, WG } from "./kernels.js";
import { THERMO_WGSL } from "./thermo.js";

export const RHO_L = 998.0;

export interface InjectorConfig {
  z: number;
  flowKgS: number;
  T: number;
  /** Mass-median diameter (m) and geometric standard deviation; the classes are equal-mass bins. */
  dMmd: number;
  gsd?: number;
  /** Injection speed (m/s) and the cone's half angle (deg), about the cone axis. */
  v0?: number;
  coneHalfAngleDeg?: number;
  /** A ring of nozzles at this radius (0: on the axis), sampled as a continuous ring (as spray_cfd). */
  rRing?: number;
  /** The cone axis points down (0), tilted toward the tube axis by this angle, or up (180). */
  axisAngleDeg?: number;
  qFracRayleigh?: number;
  polarity?: number;
}

export interface SprayConfig {
  injectors: InjectorConfig[];
  /** Size classes per injector (equal-mass log-normal bins, as spray_tower.lognormal_bins). */
  classes?: number;
  /** Parcels injected per class per gas step. */
  perStep?: number;
  /** Hover cutoff (s): parcels older than this leave as "hover". */
  tMax?: number;
  /** Binomial filter passes per axis on the deposited force (kernel width, see above). */
  nFilter?: number;
  /** The self-induced-velocity correction (default on), and the discrete kernel's gain on the
   * regularised-Oseenlet estimate (calibrated on the settling drop, validation/solver3d_phase2). */
  selfCorrection?: boolean;
  selfGain?: number;
  /** Liquid density (kg/m^3). */
  rhoL?: number;
  /** Two-way coupling on (default); off: one-way (the gas never sees the drops). */
  twoWay?: boolean;
  seed?: number;
  /** For tests: hold every parcel's position (it still integrates its velocity and pushes the gas). */
  pinned?: boolean;
  /** For tests: a single parcel, instead of injectors: position, velocity, radius, number weight. */
  single?: { x: [number, number, number]; v: [number, number, number]; a: number; wt: number; T?: number };
  /** Drop heat and mass transfer with the gas (spray_cfd's trace_reference): the scalar slots of the
   * gas temperature (C) and humidity ratio (kg/kg dry air), and the drop model. Off: drops keep
   * their temperature and mass. */
  thermo?: { T: number; w: number; dropModel?: "ranz" | "as_conduction"; lowMach?: boolean } | null;
}

export const FATES = ["top", "bottom", "wall", "hover", "evaporated"] as const;

const Q = uniformStruct([
  ["capacity", "u32"],
  ["selfCorr", "u32"],
  ["twoWay", "u32"],
  ["pinned", "u32"],
  ["gravity", "vec3f"],
  ["rhoL", "f32"],
  ["rhoG", "f32"],
  ["mu", "f32"],
  ["sigma", "f32"],
  ["tMax", "f32"],
  ["lz", "f32"],
  ["periodicZ", "u32"],
  ["nClasses", "u32"],
  ["invCellVol", "f32"],
  ["thermo", "u32"],
  ["slotT", "u32"],
  ["slotW", "u32"],
  ["asDrop", "u32"],
  ["phase", "u32"],
  ["mistBins", "u32"],
  ["selfGain", "f32"],
  ["filmNtheta", "u32"],
  ["fogOn", "u32"],
] as const);

/** Inverse standard-normal CDF (Acklam's rational approximation, |error| < 1.2e-9). */
export function normPpf(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) / ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1);
  }
  if (p > 1 - pl) return -normPpf(1 - p);
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0]! * r + a[1]!) * r + a[2]!) * r + a[3]!) * r + a[4]!) * r + a[5]!) * q) / (((((b[0]! * r + b[1]!) * r + b[2]!) * r + b[3]!) * r + b[4]!) * r + 1);
}

/** Equal-mass log-normal size classes (diameters), as spray_tower.lognormal_bins. */
export function lognormalBins(mmd: number, gsd: number, n: number): number[] {
  return Array.from({ length: n }, (_, k) => mmd * Math.exp(Math.log(Math.max(gsd, 1 + 1e-6)) * normPpf((k + 0.5) / n)));
}

/** Rayleigh charge limit (C) of a water drop of radius a at T (C), surface tension from T. */
export function rayleighCharge(a: number, T: number): number {
  const sigma = 0.0757 - 1.5e-4 * T;
  return 8 * Math.PI * Math.sqrt(8.854e-12 * sigma * a ** 3);
}

function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface ParcelGrid {
  nx: number;
  ny: number;
  nz: number;
  h: number;
  hz: number;
  periodicZ: boolean;
  /** Physical length of the tube (open z: (nz - 1) hz). */
  lz: number;
}

/** The kernel width sigma (m) of trilinear deposit + nFilter passes + trilinear interpolation. */
export function kernelSigma(g: { h: number; hz: number }, nFilter: number): number {
  const v = (hh: number) => hh * hh * (1 / 3 + nFilter / 2);
  return Math.cbrt(Math.sqrt(v(g.h)) * Math.sqrt(v(g.h)) * Math.sqrt(v(g.hz)));
}

function parcelStepSpec(sdf: string) {
  return {
    label: "solver3d/parcels/step",
    workgroupSize: WG,
    bindings: {
      P: { uniform: FLOW_PARAMS, structName: "FlowParams" },
      Q: { uniform: Q, structName: "ParcelParams" },
      mask: { storage: "array<u32>" },
      vin: { storage: "array<vec4f>" },
      inflow: { storage: "array<vec4f>" },
      pos: { storage: "array<vec4f>", access: "read_write" },
      vel: { storage: "array<vec4f>", access: "read_write" },
      prop: { storage: "array<vec4f>", access: "read_write" },
      aux: { storage: "array<vec4f>", access: "read_write" },
      src: { storage: "array<atomic<u32>>", access: "read_write" },
      fates: { storage: "array<atomic<u32>>", access: "read_write" },
      wallDep: { storage: "array<atomic<u32>>", access: "read_write" },
      scl: { storage: "array<vec4f>" },
      hsrc: { storage: "array<atomic<u32>>", access: "read_write" },
      pre: { storage: "array<atomic<u32>>", access: "read_write" },
      est: { storage: "array<vec4f>" },
      mist: { storage: "array<vec4f>" },
      mistSink: { storage: "array<atomic<u32>>", access: "read_write" },
    },
    preamble: commonWgsl(sdf) + /* wgsl */ `
fn inflowAt(p: vec3i) -> vec4f { return inflow[wrapc(p.x, P.nx) + P.nx * wrapc(p.y, P.ny)]; }
fn Vc(a: u32, p: vec3i) -> f32 {
  if (P.openZ != 0u && p.z < 0) {
    let b = inflowAt(p);
    if (a == 2u) { return b.z; }
    return 2.0 * b[a] - vin[cidx(vec3i(p.x, p.y, 0))][a];
  }
  return vin[cidx(p)][a];
}
${INTERP_WGSL}
${atomicAddF32("src", "srcAdd")}
${atomicAddF32("fates", "fateAdd")}
${atomicAddF32("wallDep", "wallAdd")}
${atomicAddF32("hsrc", "hsrcAdd")}
${THERMO_WGSL}
// Scalar slot k at x, trilinear over the fluid-centre cells (renormalised).
fn interpScalar(k: u32, x: vec3f) -> f32 {
  let g = (x - P.origin) / spacing() - vec3f(0.5);
  let fl = floor(g);
  let f = g - fl;
  let i0 = vec3i(fl);
  var acc = 0.0;
  var ws = 0.0;
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    let q = cidx(i0 + o);
    if ((mask[q] & ${MASK.CENTRE}u) != 0u) { acc += w * scl[q][k]; ws += w; }
  }
  return select(scl[cidx(vec3i(floor((x - P.origin) / spacing())))][k], acc / ws, ws > 0.0);
}
// (dh J, dw kg) into the fluid cells around x, trilinear.
fn depositScalar(x: vec3f, dh: f32, dw: f32) {
  let g = (x - P.origin) / spacing() - vec3f(0.5);
  let fl = floor(g);
  let f = g - fl;
  let i0 = vec3i(fl);
  var ws = 0.0;
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    if ((mask[cidx(i0 + o)] & ${MASK.CENTRE}u) != 0u) { ws += w; }
  }
  if (ws <= 0.0) { return; }
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    let q = cidx(i0 + o);
    if ((mask[q] & ${MASK.CENTRE}u) != 0u) { hsrcAdd(2u * q, dh * w / ws); hsrcAdd(2u * q + 1u, dw * w / ws); }
  }
}
// Deposit val (m/s^2 at one node's worth of volume) of component a at x, trilinear over the open
// nodes only (renormalised: nothing is lost into a wall).
fn deposit(a: u32, x: vec3f, val: f32) {
  let g = (x - P.origin) / spacing() - vec3f(0.5) + 0.5 * vec3f(unit(a));
  let fl = floor(g);
  let f = g - fl;
  let i0 = vec3i(fl);
  var wsum = 0.0;
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    if (isOpen(a, mask[cidx(i0 + o)])) { wsum += w; }
  }
  if (wsum <= 0.0) { return; }
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    let q = cidx(i0 + o);
    if (isOpen(a, mask[q])) { srcAdd(4u * q + a, val * w / wsum); }
  }
}
${atomicAddF32("pre", "preAdd")}
${atomicAddF32("mistSink", "sinkAdd")}
// Trilinear weights of component a's nodes around x (a = 3: cell centres), and their cells.
fn weights(a: u32, x: vec3f, w: ptr<function, array<f32, 8>>, q: ptr<function, array<u32, 8>>) {
  var sh = vec3f(0.5);
  if (a < 3u) { sh = vec3f(0.5) - 0.5 * vec3f(unit(a)); }
  let g = (x - P.origin) / spacing() - sh;
  let fl = floor(g);
  let f = g - fl;
  let i0 = vec3i(fl);
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    (*w)[c] = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    (*q)[c] = cidx(i0 + o);
  }
}
fn depositPre(a: u32, x: vec3f, val: f32, K: f32) {
  var w: array<f32, 8>;
  var q: array<u32, 8>;
  weights(a, x, &w, &q);
  var ws = 0.0;
  for (var c = 0u; c < 8u; c++) { if (isOpen(a, mask[q[c]])) { ws += w[c]; } }
  if (ws <= 0.0) { return; }
  for (var c = 0u; c < 8u; c++) {
    if (isOpen(a, mask[q[c]])) { preAdd(12u * q[c] + a, val * w[c] / ws); preAdd(12u * q[c] + 4u + a, K * w[c] / ws); }
  }
}
fn depositPreScalar(x: vec3f, dh: f32, dw: f32, Kh: f32, Kw: f32) {
  var w: array<f32, 8>;
  var q: array<u32, 8>;
  weights(3u, x, &w, &q);
  var ws = 0.0;
  for (var c = 0u; c < 8u; c++) { if ((mask[q[c]] & ${MASK.CENTRE}u) != 0u) { ws += w[c]; } }
  if (ws <= 0.0) { return; }
  for (var c = 0u; c < 8u; c++) {
    if ((mask[q[c]] & ${MASK.CENTRE}u) != 0u) {
      let b = 12u * q[c] + 8u;
      preAdd(b, dh * w[c] / ws); preAdd(b + 1u, dw * w[c] / ws); preAdd(b + 2u, Kh * w[c] / ws); preAdd(b + 3u, Kw * w[c] / ws);
    }
  }
}
// The estimated gas increments (estimate kernel) at x: velocity component a, or scalar k (0 T, 1 w).
fn interpEst(a: u32, x: vec3f) -> f32 {
  var w: array<f32, 8>;
  var q: array<u32, 8>;
  weights(a, x, &w, &q);
  var acc = 0.0;
  for (var c = 0u; c < 8u; c++) { acc += w[c] * est[2u * q[c]][a]; }
  return acc;
}
// sum of the squared trilinear weights at x (a parcel's own deposit seen back at its position)
fn ownWeight(a: u32, x: vec3f) -> f32 {
  var w: array<f32, 8>;
  var q: array<u32, 8>;
  weights(a, x, &w, &q);
  var s2 = 0.0;
  for (var c = 0u; c < 8u; c++) { s2 += w[c] * w[c]; }
  return s2;
}
fn interpEstK(x: vec3f) -> f32 {
  var w: array<f32, 8>;
  var q: array<u32, 8>;
  weights(3u, x, &w, &q);
  var acc = 0.0;
  for (var c = 0u; c < 8u; c++) { acc += w[c] * est[2u * q[c]].w; }
  return acc;
}
fn interpEstS(k: u32, x: vec3f) -> f32 {
  var w: array<f32, 8>;
  var q: array<u32, 8>;
  weights(3u, x, &w, &q);
  var acc = 0.0;
  var ws = 0.0;
  for (var c = 0u; c < 8u; c++) { if ((mask[q[c]] & ${MASK.CENTRE}u) != 0u) { acc += w[c] * est[2u * q[c] + 1u][k]; ws += w[c]; } }
  return select(0.0, acc / ws, ws > 0.0);
}
fn fate(k: u32, cls: u32, mass: f32) { fateAdd(cls * 8u + k, mass); }
const EPS0_P = 8.854e-12;
`,
    body: /* wgsl */ `
// Two passes per gas step (Q.phase), conservative semi-implicit coupling:
//  0: at the gas state of the step's end, each parcel deposits its explicit impulse and heat/vapour
//     exchange into pre[], with the linearisation coefficients K (gas-mass-relative loadings);
//     the estimate kernel turns them into the gas increments the implicit pointwise coupling gives,
//     d_explicit / (1 + K) (the spray core can hold 100x a cell's gas mass: explicit sources overshoot);
//  1: each parcel moves and exchanges against the gas state plus those increments, and deposits what
//     it actually exchanged (src, hsrc): the gas gets exactly what the drops lost.
if (index >= Q.capacity) { return; }
var ps = pos[index];
if (ps.w != 1.0) { return; }
var vv = vel[index];
let dt = P.dt;
let age = vv.w + dt;                         // negative until the parcel's birth this submit
if (age < 0.0) { if (Q.phase == 1u) { vv.w = age; vel[index] = vv; } return; }
let pr = prop[index];
let ax = aux[index];
let a = pr.x;
let wt = pr.w;
let cls = u32(ax.y);
let m = Q.rhoL * 4.18879020 * a * a * a;
let x = ps.xyz;
var rhoG = Q.rhoG;
var Tg = 0.0;
var wg = 0.0;
var rg = Q.rhoG;
if (Q.thermo != 0u) {
  Tg = interpScalar(Q.slotT, x);
  wg = interpScalar(Q.slotW, x);
  if (Q.phase == 1u) {
    // As for the velocity: only the other drops' share of the estimated T and w increments (the own
    // part bounded by the drop's capacity relaxing at its conduction-limited rate).
    let rg0 = rhoDry(Tg, max(wg, 0.0));
    let tauT0 = m * CP_L / (2.0 * PI * a * 2.0 * K_G);
    let kOwnH = wt * m * CP_L * Q.invCellVol / (rg0 * CP_A) * min(1.0, dt / tauT0) * ownWeight(3u, x);
    var wsum: array<f32, 8>;
    var qs: array<u32, 8>;
    weights(3u, x, &wsum, &qs);
    var kh = 0.0;
    for (var c = 0u; c < 8u; c++) { kh += wsum[c] * est[2u * qs[c] + 1u].z; }
    let shareS = select(0.0, clamp((kh - kOwnH) / kh, 0.0, 1.0), kh > 1e-12);
    Tg += shareS * interpEstS(0u, x);
    wg += shareS * interpEstS(1u, x);
  }
  wg = max(wg, 0.0);
  rg = rhoDry(Tg, wg);
  rhoG = rg * (1.0 + wg);
}
let v = vv.xyz;
var useen = vec3f(interpComp(0u, x), interpComp(1u, x), interpComp(2u, x));
if (Q.phase == 1u && Q.twoWay != 0u) {
  // The gas increment the OTHER drops drive this step: the estimate's share (K - K_own) / K, K the
  // loading the estimate was made with and K_own this parcel's part of it (seen back through its own
  // weights). A lone drop's own push is its self-induced disturbance -- not something it may feel.
  let re1 = rhoG * length(v - useen) * 2.0 * a / Q.mu;
  let tau1 = Q.rhoL * 4.0 * a * a / (18.0 * Q.mu * (1.0 + 0.15 * pow(re1, 0.687)));
  let kOwn = wt * m * (1.0 - exp(-dt / tau1)) * Q.invCellVol / rhoG * ownWeight(2u, x);
  let kAll = interpEstK(x);
  let share = select(0.0, clamp((kAll - kOwn) / kAll, 0.0, 1.0), kAll > 1e-12);
  useen += share * vec3f(interpEst(0u, x), interpEst(1u, x), interpEst(2u, x));
}
let vrel0 = length(v - useen);
let re0 = rhoG * vrel0 * 2.0 * a / Q.mu;
var fre = 1.0 + 0.15 * pow(re0, 0.687);
var u = useen;
if (Q.selfCorr != 0u) {
  // The regularised Oseenlet's centre value: the Stokes estimate times Phi(Re_sigma) (the slip carries
  // the disturbance away; quadrature fit, 0.13%), times the discrete kernel's gain (calibrated on the
  // settling drop: 0.83, the same from Re_sigma 0.5 to 40).
  let reS = rhoG * vrel0 * Q.sigma / Q.mu;
  let phi = inverseSqrt(1.0 + 0.92407 * reS + 0.28033 * reS * reS);
  let k = min(0.797 * fre * a / Q.sigma * Q.selfGain * phi, 0.5);
  u = (useen - k * v) / (1.0 - k);
  let re = rhoG * length(v - u) * 2.0 * a / Q.mu;
  fre = 1.0 + 0.15 * pow(re, 0.687);
}
let tau = Q.rhoL * 4.0 * a * a / (18.0 * Q.mu * fre);
let veq = u + Q.gravity * tau;
let e = exp(-dt / tau);
let g1 = tau * (1.0 - e);
let dx = veq * dt + (v - veq) * g1;
let vnew = veq + (v - veq) * e;
// The drops' impulse on the gas as an acceleration of one node's gas.
let I = -wt * m * ((vnew - v) - Q.gravity * dt);
let acc = I * Q.invCellVol / (rhoG * dt);
let Km = wt * m * (1.0 - e) * Q.invCellVol / rhoG;
// Heat and mass (spray_cfd.trace_reference, per gas step): the quasi-steady wet bulb, the drop's
// temperature relaxing toward it (exponential integrator, finite-conductivity lag for
// as_conduction), the vapour and enthalpy it exchanges.
var prn = pr;
var axn = ax;
var mNew = m;
var dHc = 0.0;
var dWc = 0.0;
var Kh = 0.0;
var Kw = 0.0;
if (Q.thermo != 0u) {
  let Td = pr.y;
  let q = pr.z;
  var ns = transferNumbers(a, vrel0, rhoG);
  var chi = 1.0;
  if (Q.asDrop != 0u) {
    let fa = filmAS(a, q, vrel0, rhoG, Td, Tg, wg, ns.x, ns.y);
    ns = fa.xy;
    chi = fa.z;
  }
  let T0 = select(Td - 1.0, ax.z, ax.w > 0.5);
  let Teq = wetBulb(a, q, Tg, wg, ns.x, ns.y, 2, T0);
  let dpdT = dpSatdT(Td) / (R_V * (Td + 273.15));
  let Dv = vaporDiffusivity(Tg);
  let Gd = 2.0 * PI * a * (ns.x * K_G + latentHeat(Td) * ns.y * Dv * dpdT);
  var tauT = max(m * CP_L / Gd, 1e-9);
  var lag = 0.0;
  if (Q.asDrop != 0u) { lag = conductionLag(Gd / (4.0 * PI * a * chi * kLiquid(Td))); }
  tauT = tauT * (1.0 + lag);
  let eT = exp(-dt / tauT);
  let Tavg = Teq + (Td - Teq) * tauT / dt * (1.0 - eT);
  let Ts = select(Tavg, (Tavg + lag * Teq) / (1.0 + lag), Q.asDrop != 0u);
  let rates = dropRates(a, q, Ts, Tg, wg, ns.x, ns.y);
  // Evaporation capped at 20% of the mass per gas step (spray_cfd shortens the parcel's step there).
  let md = max(rates.x, -0.2 * m / dt);
  let qc = rates.y;
  let Tx = select(select(Tavg, Tg, md > 0.0), Ts, Q.asDrop != 0u);
  mNew = max(m + md * dt, 1e-30);
  var dH = (qc + md * (L0 + CP_V * Tx)) * dt;
  var Tnew = (m * CP_L * Td + dH) / (mNew * CP_L);
  let lo = min(min(Td, Teq), Tg);
  let hi = max(max(Td, Teq), Tg);
  if (Tnew < lo || Tnew > hi) {
    Tnew = Teq + (Td - Teq) * eT;
    dH = mNew * CP_L * Tnew - m * CP_L * Td;
  }
  let perKg = Q.invCellVol / rg;
  // Deposited as absolute enthalpy (J) and vapour (kg); the cells convert with their own dry-air mass.
  dHc = -wt * dH;
  dWc = -wt * md * dt;
  // Linearisations in the gas state (as spray_cfd's Bh / Aw): the heat and the vapour conductance
  // over the step, capped at what the drops' own capacity can take in one passage.
  let cap = wt * m * CP_L * (1.0 - eT);
  let gh = 2.0 * PI * a * ns.x * K_G / (1.0 + lag);
  let gv = 2.0 * PI * a * ns.y * Dv * rg / (1.0 + lag);
  let wsT = dpSatdT(Tavg) * 0.622 * P_ATM / ((P_ATM - pSat(Tavg)) * (P_ATM - pSat(Tavg)));
  Kh = min(wt * gh * dt, cap) * perKg / (CP_A + wg * CP_V);
  Kw = min(wt * gv * dt, cap / (latentHeat(Tavg) * wsT)) * perKg;
  prn.x = pow(mNew / (Q.rhoL * 4.18879020), 1.0 / 3.0);
  prn.y = Tnew;
  axn.z = Teq;
  axn.w = 1.0;
}
// Next to a prescribed inflow (or the outlet's ghost layer) the gas cannot take a body force or a
// source: drops raining out through the inlet would pull the gas against a fixed inflow plane (and
// their deposits would wrap into the ghost layer). Within 3 cells of the inlet and 2 of the outlet
// the parcels move and leave as usual but do not couple.
let buffer = Q.periodicZ == 0u && (x.z < 3.0 * P.hz || x.z > Q.lz - 2.0 * P.hz);
if (buffer) { dHc = 0.0; dWc = 0.0; Kh = 0.0; Kw = 0.0; prn = pr; axn = ax; mNew = m; }   // no exchange: the drop keeps its water
if (Q.phase == 0u) {
  if (buffer) { return; }
  if (Q.twoWay != 0u) {
    depositPre(0u, x, acc.x, Km);
    depositPre(1u, x, acc.y, Km);
    depositPre(2u, x, acc.z, Km);
  }
  if (Q.thermo != 0u) { depositPreScalar(x, dHc, dWc, Kh, Kw); }
  return;
}
if (Q.twoWay != 0u && !buffer) {
  deposit(0u, x, acc.x);
  deposit(1u, x, acc.y);
  deposit(2u, x, acc.z);
}
if (Q.thermo != 0u && !buffer) { depositScalar(x, dHc, dWc); }
// Mist scavenging (spray_cfd._scavenge_rate's efficiency): the drops sweep up mist of their cell
// into their own mass; the mist loses the same (at most half of a cell's per step).
if (Q.mistBins > 0u && !buffer) {
  let cell = cidx(vec3i(floor((x - P.origin) / spacing())));
  let Nm = mist[2u * cell];
  let Mm = mist[2u * cell + 1u];
  let rdc = select(Q.rhoG, rg, Q.thermo != 0u);
  var gain = 0.0;
  for (var k = 0u; k < Q.mistBins; k++) {
    if (Nm[k] <= 0.0 || Mm[k] <= 0.0) { continue; }
    let am = clamp(pow(Mm[k] / Nm[k] / (Q.rhoL * 4.18879020), 1.0 / 3.0), 1e-8, 1e-4);
    let eff = scavengeEfficiency(am, a, vrel0, pr.z * pr.z);
    let rate = eff * PI * (a + am) * (a + am) * max(vrel0, 1e-3) * rdc * Mm[k];   // kg/s per drop
    let dMk = min(wt * rate * dt * Q.invCellVol / rdc, 0.5 * Mm[k]);           // per kg dry air
    sinkAdd(8u * cell + k, dMk);
    sinkAdd(8u * cell + 4u + k, dMk * Nm[k] / Mm[k]);
    gain += dMk * rdc / Q.invCellVol / wt;
  }
  mNew = mNew + gain;
  prn.x = pow(mNew / (Q.rhoL * 4.18879020), 1.0 / 3.0);
}
// The fog section (mist.ts, fog mode: its state and sinks follow the mist's in the same buffers) is
// scavenged the same way; its drops' dry volume and kappa-volume go with them (components 0-2 in
// proportion), the interstitial CCN stay.
if (Q.fogOn != 0u && !buffer) {
  let cell = cidx(vec3i(floor((x - P.origin) / spacing())));
  let Nf = mist[2u * P.n + 2u * cell];
  let Mf = mist[2u * P.n + 2u * cell + 1u].x;
  if (Nf.x > 0.0 && Mf > 0.0) {
    let rdc = select(Q.rhoG, rg, Q.thermo != 0u);
    let am = clamp(pow(Mf / Nf.x / (Q.rhoL * 4.18879020), 1.0 / 3.0), 1e-8, 1e-4);
    let eff = scavengeEfficiency(am, a, vrel0, pr.z * pr.z);
    let rate = eff * PI * (a + am) * (a + am) * max(vrel0, 1e-3) * rdc * Mf;
    let dMf = min(wt * rate * dt * Q.invCellVol / rdc, 0.5 * Mf);
    let fr = dMf / Mf;
    let so = 8u * P.n + 8u * cell;
    sinkAdd(so, dMf);
    sinkAdd(so + 4u, fr * Nf.x);
    sinkAdd(so + 5u, fr * Nf.y);
    sinkAdd(so + 6u, fr * Nf.z);
    mNew = mNew + dMf * rdc / Q.invCellVol / wt;
    prn.x = pow(mNew / (Q.rhoL * 4.18879020), 1.0 / 3.0);
  }
}
var xn = x;
if (Q.pinned == 0u) { xn = x + dx; }
if (Q.periodicZ != 0u) { xn.z = xn.z - Q.lz * floor(xn.z / Q.lz); }
vv = vec4f(vnew, age);
prn.z = sign(prn.z) * min(abs(prn.z), 8.0 * PI * sqrt(EPS0_P * (0.0756 - 1.4e-4 * prn.y) * prn.x * prn.x * prn.x));
var state = 1.0;
if (sdf(xn) < 0.0) {
  state = 4.0; fate(2u, cls, wt * mNew);
  let k = u32(clamp(xn.z / P.hz, 0.0, f32(P.nz - 1u)));
  if (Q.filmNtheta > 0u) {
    let th = atan2(xn.y, xn.x) + select(0.0, 6.28318530718, atan2(xn.y, xn.x) < 0.0);
    let jb = min(u32(th / 6.28318530718 * f32(Q.filmNtheta)), Q.filmNtheta - 1u);
    let fb = jb + Q.filmNtheta * k;
    wallAdd(4u * fb, wt * mNew);
    wallAdd(4u * fb + 1u, wt * mNew * 4186.0 * prn.y);
  } else {
    wallAdd(k, wt * mNew);
  }
} else if (Q.periodicZ == 0u && xn.z >= Q.lz) {
  state = 2.0; fate(0u, cls, wt * mNew);
} else if (Q.periodicZ == 0u && xn.z < 0.0) {
  state = 3.0; fate(1u, cls, wt * mNew);
} else if (mNew < 1e-6 * ax.x) {
  state = 5.0; fate(4u, cls, wt * mNew);
} else if (vv.w > Q.tMax) {
  state = 6.0; fate(3u, cls, wt * mNew);
}
prop[index] = prn;
aux[index] = axn;
pos[index] = vec4f(xn, state);
vel[index] = vv;`,
  } as const;
}

const APPLY_PARAMS = uniformStruct([
  ["n", "u32"],
  ["slotT", "u32"],
  ["slotW", "u32"],
  ["lowMach", "u32"],
  ["dt", "f32"],
  ["thermo", "u32"],
  ["invCellVol", "f32"],
] as const);

/** The drops' accumulated (dh, dw) per kg of dry air -> the gas scalars, conservatively:
 * T += (dh - (L0 + cp_v T) dw) / (cp_a + w cp_v), w += dw (h = cp_a T + w (L0 + cp_v T)); and the
 * low-Mach divergence they imply at constant pressure, div u = dT / T_K + (1.608 / (1 + 1.608 w) -
 * 1 / (1 + w)) dw, per unit time (divSrc, read by the projection). Zeroes hsrc. */
const APPLY = {
  label: "solver3d/parcels/apply-scalars",
  workgroupSize: WG,
  bindings: {
    A: { uniform: APPLY_PARAMS, structName: "ApplyParams" },
    hsrc: { storage: "array<u32>", access: "read_write" },
    scl: { storage: "array<vec4f>", access: "read_write" },
    divSrc: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= A.n) { return; }
let dh0 = bitcast<f32>(hsrc[2u * index]);
let dw0 = bitcast<f32>(hsrc[2u * index + 1u]);
hsrc[2u * index] = 0u;
hsrc[2u * index + 1u] = 0u;
if (dh0 == 0.0 && dw0 == 0.0) { divSrc[index] = 0.0; return; }
var s = scl[index];
let T = s[A.slotT];
let w = s[A.slotW];
// J and kg -> per kg of this cell's dry air (its mass at the state the drops exchanged with; a cooled
// cell's extra air arrives through the low-Mach divergence, not by changing w).
let mDry = (101325.0 - w * 101325.0 / (0.622 + w)) / (287.05 * (T + 273.15)) / A.invCellVol;
let dh = dh0 / mDry;
let dw = dw0 / mDry;
let dT = (dh - (2.501e6 + 1860.0 * T) * dw) / (1006.0 + w * 1860.0);
s[A.slotT] = T + dT;
s[A.slotW] = w + dw;
scl[index] = s;
divSrc[index] = select(0.0, (dT / (T + 273.15) + (1.608 / (1.0 + 1.608 * w) - 1.0 / (1.0 + w)) * dw) / A.dt, A.lowMach != 0u);`,
} as const;

/** The implicit pointwise gas increments from pass 0's deposits: velocity acc dt / (1 + K) per
 * component; T and w from (dh, dw) / (1 + K_h, K_w). Zeroes pre. */
const ESTIMATE = {
  label: "solver3d/parcels/estimate",
  workgroupSize: WG,
  bindings: {
    A: { uniform: APPLY_PARAMS, structName: "ApplyParams" },
    pre: { storage: "array<u32>", access: "read_write" },
    scl: { storage: "array<vec4f>" },
    est: { storage: "array<vec4f>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= A.n) { return; }
let b = 12u * index;
var v: array<f32, 12>;
for (var k = 0u; k < 12u; k++) { v[k] = bitcast<f32>(pre[b + k]); pre[b + k] = 0u; }
let du = vec4f(v[0] * A.dt / (1.0 + v[4]), v[1] * A.dt / (1.0 + v[5]), v[2] * A.dt / (1.0 + v[6]), (v[4] + v[5] + v[6]) / 3.0);
var ds = vec4f(0.0);
if (A.thermo != 0u) {
  let s = scl[index];
  let T = s[A.slotT];
  let w = s[A.slotW];
  let mDry = (101325.0 - w * 101325.0 / (0.622 + w)) / (287.05 * (T + 273.15)) / A.invCellVol;
  let dhk = v[8] / mDry;
  let dwk = v[9] / mDry;
  let dT = (dhk - (2.501e6 + 1860.0 * T) * dwk) / (1006.0 + w * 1860.0);
  ds = vec4f(dT / (1.0 + v[10]), dwk / (1.0 + v[11]), v[10], v[11]);
}
est[2u * index] = du;
est[2u * index + 1u] = ds;`,
} as const;

/** src (f32 bits in u32 atomics, 4 per cell) -> fsrc vec4, and zeroes src. */
const GATHER = {
  label: "solver3d/parcels/gather",
  workgroupSize: WG,
  bindings: { src: { storage: "array<u32>", access: "read_write" }, out: { storage: "array<vec4f>", access: "read_write" } },
  body: /* wgsl */ `
if (index >= arrayLength(&out)) { return; }
let b = 4u * index;
out[index] = vec4f(bitcast<f32>(src[b]), bitcast<f32>(src[b + 1u]), bitcast<f32>(src[b + 2u]), 0.0);
src[b] = 0u; src[b + 1u] = 0u; src[b + 2u] = 0u; src[b + 3u] = 0u;`,
} as const;

const FILTER_PARAMS = uniformStruct([
  ["nx", "u32"],
  ["ny", "u32"],
  ["nz", "u32"],
  ["axis", "u32"],
] as const);

/** One conservative binomial pass along `axis` over the open nodes of each component:
 * s += (1/4) sum over the two axis neighbours that are open of (s_nb - s). */
const FILTER = {
  label: "solver3d/parcels/filter",
  workgroupSize: WG,
  bindings: { F: { uniform: FILTER_PARAMS, structName: "FilterParams" }, mask: { storage: "array<u32>" }, sin: { storage: "array<vec4f>" }, sout: { storage: "array<vec4f>", access: "read_write" } },
  preamble: /* wgsl */ `
fn wr(a: i32, n: u32) -> u32 { let m = i32(n); return u32(((a % m) + m) % m); }
fn at(i: i32, j: i32, k: i32) -> u32 { return wr(i, F.nx) + F.nx * (wr(j, F.ny) + F.ny * wr(k, F.nz)); }`,
  body: /* wgsl */ `
let n = F.nx * F.ny * F.nz;
if (index >= n) { return; }
let i = i32(index % F.nx);
let j = i32((index / F.nx) % F.ny);
let k = i32(index / (F.nx * F.ny));
var d = vec3i(0, 0, 0);
d[F.axis] = 1;
let lo = at(i - d.x, j - d.y, k - d.z);
let hi = at(i + d.x, j + d.y, k + d.z);
let m0 = mask[index];
let s = sin[index];
var o = s;
for (var a = 0u; a < 3u; a++) {
  let bit = ${MASK.U}u << a;
  if ((m0 & bit) == 0u) { o[a] = 0.0; continue; }
  if ((mask[lo] & bit) != 0u) { o[a] += 0.25 * (sin[lo][a] - s[a]); }
  if ((mask[hi] & bit) != 0u) { o[a] += 0.25 * (sin[hi][a] - s[a]); }
}
sout[index] = o;`,
} as const;

export class ParcelSystem {
  readonly capacity: number;
  readonly sigma: number;
  readonly classes: { injector: number; d: number; m0: number }[];
  private readonly pos: GPUBuffer;
  private readonly vel: GPUBuffer;
  private readonly prop: GPUBuffer;
  private readonly aux: GPUBuffer;
  private readonly src: GPUBuffer;
  private readonly tmp: GPUBuffer;
  readonly fates: GPUBuffer;
  readonly wallDep: GPUBuffer;
  private readonly owned: GPUBuffer[] = [];
  private readonly step: BoundSpecKernel[][];
  private readonly gather: BoundSpecKernel;
  private readonly hsrc: GPUBuffer;
  private readonly pre: GPUBuffer;
  private readonly est: GPUBuffer;
  private readonly step0: BoundSpecKernel[][];
  private readonly estimate: [BoundSpecKernel, BoundSpecKernel];
  private readonly estParams: GPUBuffer;
  private readonly apply: [BoundSpecKernel, BoundSpecKernel] | null;
  private readonly applyParams: GPUBuffer | null;
  private readonly filters: BoundSpecKernel[];
  private cursor = 0;
  private readonly rng: () => number;
  /** Mass injected (kg), total. */
  injected = 0;
  readonly cfg: Required<Omit<SprayConfig, "single" | "thermo">> & { single?: SprayConfig["single"]; thermo: SprayConfig["thermo"] | null };

  constructor(
    private readonly device: GPUDevice,
    sdf: string,
    private readonly grid: ParcelGrid,
    flowParams: GPUBuffer,
    mask: GPUBuffer,
    vel: [GPUBuffer, GPUBuffer],
    scl: [GPUBuffer, GPUBuffer],
    divSrc: GPUBuffer,
    inflow: GPUBuffer,
    fsrc: GPUBuffer,
    config: SprayConfig,
    gas: { rho: number; mu: number; gravity: [number, number, number] },
    dtEstimate: number,
    mist: { bufs: [GPUBuffer, GPUBuffer]; sink: GPUBuffer; bins: number } | null = null,
    film: { ntheta: number; acc: GPUBuffer } | null = null,
    /** The mist buffers also hold the fog section (after the mist's 32 n bytes; mist.ts). */
    fog = false,
  ) {
    const c = (this.cfg = {
      classes: 5,
      perStep: 4,
      tMax: 30,
      nFilter: 2,
      selfCorrection: true,
      selfGain: 0.83,
      rhoL: RHO_L,
      twoWay: true,
      seed: 1,
      pinned: false,
      ...config,
      thermo: config.thermo ?? null,
    });
    this.rng = mulberry32(c.seed);
    this.classes = [];
    c.injectors.forEach((inj, ji) => {
      for (const d of lognormalBins(inj.dMmd, inj.gsd ?? 1.5, c.classes)) this.classes.push({ injector: ji, d, m0: c.rhoL * (Math.PI / 6) * d ** 3 });
    });
    const perStep = c.single ? 1 : this.classes.length * c.perStep;
    this.capacity = c.single ? 64 : Math.ceil(perStep * Math.min(c.tMax, 60) / Math.max(dtEstimate, 1e-6) * 1.2) + perStep * 64;
    const n = grid.nx * grid.ny * grid.nz;
    const buf = (bytes: number, label: string) => {
      const b = createStorageBuffer(device, Math.max(16, bytes), 0, label);
      this.owned.push(b);
      return b;
    };
    this.pos = buf(16 * this.capacity, "parcels/pos");
    this.vel = buf(16 * this.capacity, "parcels/vel");
    this.prop = buf(16 * this.capacity, "parcels/prop");
    this.aux = buf(16 * this.capacity, "parcels/aux");
    this.src = buf(16 * n, "parcels/src");
    this.tmp = buf(16 * n, "parcels/filter tmp");
    this.fates = buf(4 * 8 * Math.max(1, this.classes.length), "parcels/fates");
    this.wallDep = film ? film.acc : buf(4 * grid.nz, "parcels/wall deposition");
    this.hsrc = buf(8 * n, "parcels/scalar sources");
    this.pre = buf(48 * n, "parcels/pass-0 deposits");
    this.est = buf(32 * n, "parcels/gas increment estimates");
    this.sigma = kernelSigma(grid, c.nFilter);

    const kStep = defineKernel(device, parcelStepSpec(sdf));
    const qv = (phase: number) => ({
      capacity: this.capacity,
      selfCorr: c.selfCorrection ? 1 : 0,
      twoWay: c.twoWay ? 1 : 0,
      pinned: c.pinned ? 1 : 0,
      gravity: gas.gravity,
      rhoL: c.rhoL,
      rhoG: gas.rho,
      mu: gas.mu,
      sigma: this.sigma,
      tMax: c.tMax,
      lz: grid.lz,
      periodicZ: grid.periodicZ ? 1 : 0,
      nClasses: Math.max(1, this.classes.length),
      invCellVol: 1 / (grid.h * grid.h * grid.hz),
      thermo: c.thermo ? 1 : 0,
      slotT: c.thermo?.T ?? 0,
      slotW: c.thermo?.w ?? 0,
      asDrop: c.thermo?.dropModel === "as_conduction" ? 1 : 0,
      phase,
      mistBins: mist ? mist.bins : 0,
      selfGain: c.selfGain,
      filmNtheta: film ? film.ntheta : 0,
      fogOn: fog ? 1 : 0,
    });
    const [q0, q1] = [kStep.createUniform("Q", qv(0)), kStep.createUniform("Q", qv(1))];
    this.owned.push(q0, q1);
    const dummy = buf(32, "parcels/no mist");
    const mistBufs = mist ? mist.bufs : [dummy, dummy];
    const mistSink = mist ? mist.sink : buf(32, "parcels/no mist sink");
    const bindStep = (qu: GPUBuffer, k: 0 | 1, mi: 0 | 1, label: string) =>
      kStep.bind({ P: flowParams, Q: qu, mask, vin: vel[k]!, inflow, pos: this.pos, vel: this.vel, prop: this.prop, aux: this.aux, src: this.src, fates: this.fates, wallDep: this.wallDep, scl: scl[k]!, hsrc: this.hsrc, pre: this.pre, est: this.est, mist: mistBufs[mi]!, mistSink }, label);
    this.step0 = ([0, 1] as const).map((k) => ([0, 1] as const).map((mi) => bindStep(q0, k, mi, `parcels/pass0.${k}.${mi}`)));
    this.step = ([0, 1] as const).map((k) => ([0, 1] as const).map((mi) => bindStep(q1, k, mi, `parcels/pass1.${k}.${mi}`)));
    const kE = defineKernel(device, ESTIMATE);
    this.estParams = kE.createUniform("A", { n, slotT: c.thermo?.T ?? 0, slotW: c.thermo?.w ?? 0, lowMach: 0, dt: dtEstimate, thermo: c.thermo ? 1 : 0, invCellVol: 1 / (grid.h * grid.h * grid.hz) });
    this.owned.push(this.estParams);
    this.estimate = [0, 1].map((k) => kE.bind({ A: this.estParams, pre: this.pre, scl: scl[k]!, est: this.est }, `parcels/estimate.${k}`)) as [BoundSpecKernel, BoundSpecKernel];
    this.gather = defineKernel(device, GATHER).bind({ src: this.src, out: c.nFilter > 0 ? this.tmp : fsrc }, "parcels/gather");
    const kF = defineKernel(device, FILTER);
    this.filters = [];
    // Ping-pong tmp <-> fsrc, ending in fsrc: 3 axes x nFilter passes (an even count lands in tmp,
    // so the first pass goes the other way round when the count is odd... handled below).
    const passes = 3 * c.nFilter;
    let from = this.tmp;
    for (let p = 0; p < passes; p++) {
      const to = p === passes - 1 ? fsrc : from === this.tmp ? this.fsrcScratch() : this.tmp;
      const u = kF.createUniform("F", { nx: grid.nx, ny: grid.ny, nz: grid.nz, axis: p % 3 });
      this.owned.push(u);
      this.filters.push(kF.bind({ F: u, mask, sin: from, sout: to }, `parcels/filter${p}`));
      from = to;
    }
    if (c.thermo) {
      const kA = defineKernel(device, APPLY);
      this.applyParams = kA.createUniform("A", { n, slotT: c.thermo.T, slotW: c.thermo.w, lowMach: c.thermo.lowMach === false ? 0 : 1, dt: dtEstimate, thermo: 1, invCellVol: 1 / (grid.h * grid.h * grid.hz) });
      this.owned.push(this.applyParams);
      this.apply = [0, 1].map((k) => kA.bind({ A: this.applyParams!, hsrc: this.hsrc, scl: scl[k]!, divSrc }, `parcels/apply.${k}`)) as [BoundSpecKernel, BoundSpecKernel];
    } else {
      this.apply = null;
      this.applyParams = null;
    }
    if (c.single) this.writeSingle(c.single);
  }

  private scratch?: GPUBuffer;
  private fsrcScratch(): GPUBuffer {
    if (!this.scratch) {
      this.scratch = createStorageBuffer(this.device, 16 * this.grid.nx * this.grid.ny * this.grid.nz, 0, "parcels/filter tmp2");
      this.owned.push(this.scratch);
    }
    return this.scratch;
  }

  private writeSingle(s: NonNullable<SprayConfig["single"]>): void {
    this.device.queue.writeBuffer(this.pos, 0, new Float32Array([...s.x, 1]));
    this.device.queue.writeBuffer(this.vel, 0, new Float32Array([...s.v, 0]));
    this.device.queue.writeBuffer(this.prop, 0, new Float32Array([s.a, s.T ?? 20, 0, s.wt]));
    this.device.queue.writeBuffer(this.aux, 0, new Float32Array([this.cfg.rhoL * (4 / 3) * Math.PI * s.a ** 3, 0, 0, 0]));
    if (this.classes.length === 0) this.classes.push({ injector: -1, d: 2 * s.a, m0: this.cfg.rhoL * (4 / 3) * Math.PI * s.a ** 3 });
  }

  /** The gas step (for the low-Mach divergence rate); write before the submit that uses it. */
  setDt(dt: number): void {
    const n = this.grid.nx * this.grid.ny * this.grid.nz;
    const c = this.cfg.thermo;
    this.device.queue.writeBuffer(this.estParams, 0, APPLY_PARAMS.pack({ n, slotT: c?.T ?? 0, slotW: c?.w ?? 0, lowMach: 0, dt, thermo: c ? 1 : 0, invCellVol: 1 / (this.grid.h * this.grid.h * this.grid.hz) }));
    if (this.applyParams && c) {
      this.device.queue.writeBuffer(this.applyParams, 0, APPLY_PARAMS.pack({ n, slotT: c.T, slotW: c.w, lowMach: c.lowMach === false ? 0 : 1, dt, thermo: 1, invCellVol: 1 / (this.grid.h * this.grid.h * this.grid.hz) }));
    }
  }

  /** Writes the parcels injected over the next `steps` gas steps of length dt (each born at its
   * step: a negative age). Call before encoding those steps (the writes land before the submit). */
  inject(steps: number, dt: number): void {
    const c = this.cfg;
    if (c.single || c.injectors.length === 0) return;
    const per = this.classes.length * c.perStep;
    const total = per * steps;
    const P = new Float32Array(4 * total), V = new Float32Array(4 * total), Pr = new Float32Array(4 * total), A = new Float32Array(4 * total);
    let o = 0;
    for (let s = 0; s < steps; s++) {
      this.classes.forEach((cl, ci) => {
        const inj = c.injectors[cl.injector]!;
        const a = cl.d / 2;
        const wt = (inj.flowKgS / c.classes) * dt / (cl.m0 * c.perStep);
        for (let k = 0; k < c.perStep; k++) {
          // spray_cfd._spawn: a direction uniform in the cone's solid angle about -z, tilted about
          // y by axisAngleDeg, at (r_ring, 0) -- then, in 3D, the whole ring position rotated to a
          // random azimuth (spray_cfd's ring is continuous).
          const ct = 1 - this.rng() * (1 - Math.cos(((inj.coneHalfAngleDeg ?? 30) * Math.PI) / 180));
          const st = Math.sqrt(Math.max(0, 1 - ct * ct));
          const ph = 2 * Math.PI * this.rng();
          let dx = st * Math.cos(ph), dy = st * Math.sin(ph), dz = -ct;
          const al = ((inj.axisAngleDeg ?? 0) * Math.PI) / 180;
          [dx, dz] = [Math.cos(al) * dx - Math.sin(al) * dz, Math.sin(al) * dx + Math.cos(al) * dz];
          const az = 2 * Math.PI * this.rng();
          const r = inj.rRing ?? 0;
          const ca = Math.cos(az), sa = Math.sin(az);
          const v0 = inj.v0 ?? 10;
          P.set([r * ca, r * sa, inj.z, 1], 4 * o);
          V.set([v0 * (ca * dx - sa * dy), v0 * (sa * dx + ca * dy), v0 * dz, -s * dt], 4 * o);
          const q = (inj.polarity ?? 1) * (inj.qFracRayleigh ?? 0) * rayleighCharge(a, inj.T);
          Pr.set([a, inj.T, q, wt], 4 * o);
          A.set([cl.m0, ci, 0, 0], 4 * o);
          this.injected += wt * cl.m0;
          o++;
        }
      });
    }
    // Into the ring buffer from the cursor, in at most two contiguous pieces.
    let done = 0;
    while (done < total) {
      const room = Math.min(total - done, this.capacity - this.cursor);
      for (const [b, arr] of [[this.pos, P], [this.vel, V], [this.prop, Pr], [this.aux, A]] as const) {
        this.device.queue.writeBuffer(b, 16 * this.cursor, arr, 4 * done, 4 * room);
      }
      done += room;
      this.cursor = (this.cursor + room) % this.capacity;
    }
  }

  /** Encodes one parcel step (after a gas step whose final velocity is in vel[cur]) and the
   * deposited force's gather and filter into fsrc. */
  encode(pass: GPUComputePassEncoder, cur: 0 | 1, mistParity: 0 | 1 = 0): void {
    const n = this.grid.nx * this.grid.ny * this.grid.nz;
    if (this.cfg.twoWay || this.cfg.thermo) {
      this.step0[cur]![mistParity]!.runLinear(pass, this.capacity);
      this.estimate[cur].runLinear(pass, n);
    }
    this.step[cur]![mistParity]!.runLinear(pass, this.capacity);
    this.apply?.[cur].runLinear(pass, n);
    if (!this.cfg.twoWay) return;
    this.gather.runLinear(pass, n);
    for (const f of this.filters) f.runLinear(pass, n);
  }

  /** Fates (kg, cumulative) per class: {top, bottom, wall, hover, evaporated}[class]. */
  async readFates(): Promise<{ byClass: Record<(typeof FATES)[number], number>[]; wall: Float32Array }> {
    const [f, w] = await readBuffers(this.device, [{ buffer: this.fates, byteLength: this.fates.size }, { buffer: this.wallDep, byteLength: this.wallDep.size }]);
    const byClass = this.classes.map((_, c) => Object.fromEntries(FATES.map((k, i) => [k, f![8 * c + i]!])) as Record<(typeof FATES)[number], number>);
    return { byClass, wall: w! };
  }

  /** All parcel state (for tests and outputs): pos (x, y, z, state), vel (vx, vy, vz, age), prop (a, T, q, wt), aux. */
  async readParcels(): Promise<{ pos: Float32Array; vel: Float32Array; prop: Float32Array; aux: Float32Array }> {
    const [pos, vel, prop, aux] = await readBuffers(this.device, [this.pos, this.vel, this.prop, this.aux].map((buffer) => ({ buffer, byteLength: buffer.size })));
    return { pos: pos!, vel: vel!, prop: prop!, aux: aux! };
  }

  get bytes(): number {
    return this.owned.reduce((s, b) => s + b.size, 0);
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
