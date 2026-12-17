// Charged mist on a frozen flow (docs/solver3d.md section 13): inertia-free Lagrangian drops that
// charge in the corona's field and ion cloud, drift in the field to the grounded tube wall and the
// electrodes, and disperse turbulently, all on the GPU. The 3D counterpart of stonelab.ehd_particles'
// track_period (the axisymmetric reference): the same physics per parcel, in Cartesian coordinates,
// against a 3D field (Solver3D's IonCorona, or any converged corona on a Cartesian grid) or an
// axisymmetric (r, z) table (the reference's own fields, for kernel-level checks).
//
// Why parcels, not the Eulerian mist sections of mist.ts: a drop's charge is history (it charges over
// ~tau = 4 eps0 / (n e mu) ~ 1-10 ms while it crosses the ion cloud), so a section would need a charge
// moment per bin and a closure for the charge spread inside a bin; the drift velocity Z q E reaches
// metres per second for saturated 20 um drops, against which first-order upwind sections smear the
// near-wall layer that sets the capture; and the electrodes are 0.5 mm sheets, which a parcel hits by
// a segment test but a section only through cut-cell fluxes. The parcels here are one-way: the gas,
// the field and the ions are frozen (ion consumption by charging and the mist's space charge are not
// fed back; see the docs for the size of that neglect).
//
// Per parcel and step (q in elementary charges, s = the ion polarity):
//   velocity    u_gas + Z q E + g_z v_settle z,   Z = C_c / (6 pi mu a)   (inertia-free: tau_p <= 1.2 ms
//               for 20 um drops, against a residence of ~0.1 s per section)
//   charging    Pauthenier field charging, exact over the step for 0 <= s q < q_s (constant E, n):
//               q(t) = q_s t'/(t' + tau), advanced from the t' that reproduces q; for s q < 0 the
//               attractive form q_s/tau + 4|q|/tau (explicit), as ehd_particles. Then White diffusion
//               charging dq/dt = pi a^2 n c_bar exp(-q l_B / a) (l_B the Bjerrum length), integrated
//               exactly (q(t) = (a/l_B) ln(e^{x0} + pi a c_bar n l_B t)), in Strang splitting around the
//               Pauthenier step (half White, Pauthenier, half White: second order in dt; Lie splitting
//               was -15% after one 1e-4 s step); the Coulomb-attraction factor y/(1 - e^-y) for s q < 0,
//               explicit. (The reference adds the diffusion rate at the old charge explicitly.)
//   dispersion  isotropic random walk with the pipe-flow eddy diffusivity
//               D = kappa u* y (1 - y/R) (1 - e^{-y+/26})^2 (van Driest at the tube wall), damped by
//               (1 - e^{-y_e+/26})^2 within y_e of the electrodes, and the Ito drift grad D (exact,
//               analytic) so a uniform concentration stays uniform (the well-mixed condition).
//   fates       the tube wall (r >= R), an electrode plate (inside its signed distance, or the step
//               crossing its mid-plane inside the ring), the exit plane z1; a step back through the
//               entrance z0 is reflected.
//
// Electrodes for deposition and the near-wall damping are annular plates with fully rounded edges
// (a disc is rIn = 0), periodic in z. Small features on them (tabs, tips) are not deposition targets.

import { atomicAddF32, createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import { EPS0, type ElectroSystem } from "./electrostatics.js";
import type { GridGeom } from "./geometry.js";

export const E_CHARGE = 1.602176634e-19;
export const K_BOLTZMANN = 1.380649e-23;
export const MU_AIR = 1.81e-5;
export const RHO_AIR = 1.15;
export const NU_AIR = MU_AIR / RHO_AIR;
export const RHO_WATER = 998.0;
export const G_ACC = 9.81;
export const KAPPA = 0.41;
export const ION_MASS = 4.8e-26;

export function cunningham(a: number): number {
  const kn = 0.066e-6 / a;
  return 1 + kn * (1.257 + 0.4 * Math.exp(-1.1 / kn));
}

/** Pauthenier saturation charge (C, sign-free). */
export function pauthenierSaturation(a: number, E: number, epsR = 80): number {
  return 4 * Math.PI * EPS0 * ((3 * epsR) / (epsR + 2)) * E * a * a;
}

/** Bjerrum length e^2 / (4 pi eps0 k T). */
export function bjerrum(T = 293.15): number {
  return (E_CHARGE * E_CHARGE) / (4 * Math.PI * EPS0 * K_BOLTZMANN * T);
}

/** Mean ion thermal speed sqrt(8 k T / (pi m_ion)). */
export function ionMeanSpeed(T = 293.15): number {
  return Math.sqrt((8 * K_BOLTZMANN * T) / (Math.PI * ION_MASS));
}

/** Fully developed turbulent pipe flow, as ehd_particles.PipeFlow (Blasius friction, 1/7 power). */
export function pipeFlow(U: number, R: number): { U: number; R: number; uStar: number; Umax: number } {
  const re = (U * 2 * R) / NU_AIR;
  const f = re > 4000 ? 0.316 * re ** -0.25 : 64 / Math.max(re, 1);
  return { U, R, uStar: U * Math.sqrt(f / 8), Umax: (U * 60) / 49 };
}

export interface Plate {
  /** Mid-plane height, inner and outer radius (inner 0: a disc), thickness (edge radius t/2). */
  z: number;
  rIn: number;
  rOut: number;
  thickness: number;
}

/** An axisymmetric (r, z) table on cell centres (i + 1/2) dr, (j + 1/2) dz, periodic in z over nz dz. */
export interface AxiTable {
  nr: number;
  nz: number;
  dr: number;
  dz: number;
  /** vec4 per entry, index i + nr j. Velocity: (u_r, u_z, -, -). Field: (E_r, E_z, n_ion, -). */
  data: Float32Array;
}

export interface ChargedMistOptions {
  R: number;
  /** Bulk velocity (sets u* and, without a table, the 1/7-power profile). */
  U: number;
  /** Domain: parcels enter at z0, leave at z1. */
  z0: number;
  z1: number;
  /** Field: a 3D Cartesian grid (vec4 (E_x, E_y, E_z, n_ion) per cell, cell index i + nx (j + ny k)),
   * z-periodic over nz hz when `periodic`, optionally one azimuthal sector of `sectors` (rotated into
   * place); or an axisymmetric table (E_r, E_z, n_ion). */
  field: { kind: "grid"; geom: GridGeom; data: Float32Array; periodic: boolean; sectors?: number } | { kind: "axi"; table: AxiTable };
  /** Gas velocity: the 1/7-power pipe profile, or an axisymmetric (u_r, u_z) table (periodic in z). */
  velocity?: AxiTable;
  /** A 3D gas velocity and eddy diffusivity on the field's grid (`field.kind` "grid", same geometry and
   * periodicity), vec4 (u, v, w, D) per cell, e.g. an LES time mean plus its resolved + SGS diffusivity. D is
   * damped like the pipe's (van Driest at the tube wall and the plates) and its gradient (the Ito drift) is
   * taken by central differences; dScale multiplies it. Overrides `velocity`. */
  velocity3d?: Float32Array;
  /** First-order inertial drift of the drops (Maxey's v = u - tau_p Du/Dt, tau_p = v_settle / g):
   * "centripetal": only + tau_p u_theta^2 / r along r (the swirl's centrifugal drift); "full": the gas
   * velocity field's (u . grad) u by central differences (steady field). Default "none". */
  inertia?: "none" | "centripetal" | "full";
  plates?: Plate[];
  /** Plate z period (0: the plates are not repeated). */
  platePeriod?: number;
  mobility: number;
  polarity: 1 | -1;
  epsR?: number;
  T?: number;
  /** Gravity along z per unit g: -1 (default) when the flow runs up (+z), 0 to switch settling off. */
  gravityZ?: number;
  /** Multiplier on the eddy diffusivity (sensitivity). */
  dScale?: number;
  dtMax?: number;
  cfl?: number;
  /** Distance over which the gas velocity's normal component into a plate is ramped to zero (default
   * 3 velocity-table cells; 0: off). */
  noPenetration?: number;
  /** The random step's rms as a fraction of the distance to the nearest surface (default 0.1). */
  cflDiffusion?: number;
  /** Smallest length the step resolves near a wall (m). */
  hMin?: number;
  /** Steps per dispatch and the cap on steps per parcel. */
  substeps?: number;
  maxSteps?: number;
  charging?: { field: boolean; diffusion: boolean };
  /** Charge only, no motion (gate b); reflect at the wall instead of depositing (gate d);
   * switch dispersion or the electric drift off. */
  frozen?: boolean;
  reflectWall?: boolean;
  noDispersion?: boolean;
  noDrift?: boolean;
  /** Radial residence bins (0: none): time-integrated number per class and radial bin. */
  radialBins?: number;
  seed?: number;
}

export interface ParcelInit {
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
  /** Charge, C. */
  q: Float32Array;
  a: Float32Array;
  /** Number flow each parcel represents (drops/s). */
  w: Float32Array;
  cls: Uint32Array;
}

export const FATE = { ALIVE: 0, EXITED: 1, WALL: 2, PLATE: 3 } as const;

export interface ChargedMistResult {
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
  /** Charge, C. */
  q: Float32Array;
  state: Uint32Array;
  steps: Uint32Array;
  /** Residence time, s. */
  tRes: Float32Array;
  /** Per class, nRad bins: integral of w dt over the parcels' time in each radial annulus (drops). */
  bins?: Float32Array;
  ms: number;
}

const WG = 128;

const P = uniformStruct([
  ["nx", "u32"], ["ny", "u32"], ["nz", "u32"], ["nP", "u32"],
  ["nSub", "u32"], ["fieldMode", "u32"], ["fieldPeriodic", "u32"], ["velMode", "u32"],
  ["nrF", "u32"], ["nzF", "u32"], ["nrV", "u32"], ["nzV", "u32"],
  ["nPlates", "u32"], ["flags", "u32"], ["nRad", "u32"], ["nSector", "u32"],
  ["seed", "u32"], ["maxSteps", "u32"], ["pad0", "u32"], ["pad1", "u32"],
  ["nearV", "f32"], ["pad3", "f32"], ["pad4", "f32"], ["pad5", "f32"],
  ["h", "f32"], ["hz", "f32"], ["ox", "f32"], ["oy", "f32"],
  ["oz", "f32"], ["lzF", "f32"], ["R", "f32"], ["Umax", "f32"],
  ["uStar", "f32"], ["nu", "f32"], ["z0", "f32"], ["z1", "f32"],
  ["dtMax", "f32"], ["cfl", "f32"], ["muIon", "f32"], ["s", "f32"],
  ["cQs", "f32"], ["lB", "f32"], ["cbar", "f32"], ["zCoef", "f32"],
  ["drF", "f32"], ["dzF", "f32"], ["drV", "f32"], ["dzV", "f32"],
  ["dScale", "f32"], ["hMin", "f32"], ["lzPlate", "f32"], ["gravZ", "f32"],
  ["tauCoef", "f32"], ["hStep", "f32"], ["kappa", "f32"], ["cflD", "f32"],
] as const);

const FLAG = { FIELD: 1, DIFF: 2, FROZEN: 4, REFLECT: 8, NODISP: 16, NODRIFT: 32, BINS: 64, CENTRI: 128, INERTIA: 256 } as const;

const STEP = {
  label: "solver3d/chargedMist/step",
  workgroupSize: WG,
  bindings: {
    P: { uniform: P, structName: "MistParams" },
    field: { storage: "array<vec4f>" },
    vel: { storage: "array<vec4f>" },
    plates: { storage: "array<vec4f>" },
    aux: { storage: "array<vec4f>" },
    pos: { storage: "array<vec4f>", access: "read_write" },
    st: { storage: "array<vec4u>", access: "read_write" },
    tres: { storage: "array<f32>", access: "read_write" },
    // [0, 4): the counters (alive parcels at [0]); [4, ...): the radial residence bins (f32 bits). One buffer so the
    // kernel fits WebGPU's default 8 storage buffers per stage.
    bins: { storage: "array<atomic<u32>>", access: "read_write" },
  },
  preamble: /* wgsl */ `
${atomicAddF32("bins", "binAdd")}
const PI = 3.14159265358979;

fn rngNext(s: ptr<function, u32>) -> f32 {
  let state = *s * 747796405u + 2891336453u;
  *s = state;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (f32(((word >> 22u) ^ word) >> 8u) + 0.5) * (1.0 / 16777216.0);
}
fn gauss2(s: ptr<function, u32>) -> vec2f {
  let u1 = rngNext(s);
  let u2 = rngNext(s);
  let m = sqrt(-2.0 * log(u1));
  return vec2f(m * cos(2.0 * PI * u2), m * sin(2.0 * PI * u2));
}
fn wrapf(v: f32, l: f32) -> f32 { return v - l * floor(v / l); }

// Axisymmetric table lookup (bilinear on cell centres, r clamped, z periodic over nzT dzT).
fn axiField(r: f32, z: f32) -> vec4f {
  let fr = clamp(r / P.drF - 0.5, 0.0, f32(P.nrF) - 1.0001);
  let i0 = u32(floor(fr));
  let tr = fr - f32(i0);
  let fz = wrapf(z, f32(P.nzF) * P.dzF) / P.dzF - 0.5;
  let jf = floor(fz);
  let tz = fz - jf;
  let j0 = u32((i32(jf) + i32(P.nzF)) % i32(P.nzF));
  let j1 = (j0 + 1u) % P.nzF;
  let i1 = i0 + 1u;
  return (1.0 - tr) * (1.0 - tz) * field[i0 + P.nrF * j0] + tr * (1.0 - tz) * field[i1 + P.nrF * j0]
       + (1.0 - tr) * tz * field[i0 + P.nrF * j1] + tr * tz * field[i1 + P.nrF * j1];
}
fn axiVel(r: f32, z: f32) -> vec4f {
  let fr = clamp(r / P.drV - 0.5, 0.0, f32(P.nrV) - 1.0001);
  let i0 = u32(floor(fr));
  let tr = fr - f32(i0);
  let fz = wrapf(z, f32(P.nzV) * P.dzV) / P.dzV - 0.5;
  let jf = floor(fz);
  let tz = fz - jf;
  let j0 = u32((i32(jf) + i32(P.nzV)) % i32(P.nzV));
  let j1 = (j0 + 1u) % P.nzV;
  let i1 = i0 + 1u;
  return (1.0 - tr) * (1.0 - tz) * vel[i0 + P.nrV * j0] + tr * (1.0 - tz) * vel[i1 + P.nrV * j0]
       + (1.0 - tr) * tz * vel[i0 + P.nrV * j1] + tr * tz * vel[i1 + P.nrV * j1];
}
fn gridAt(i: u32, j: u32, k: u32) -> vec4f { return field[i + P.nx * (j + P.ny * k)]; }
// Trilinear on the 3D grid's cell centres: x, y clamped, z periodic or clamped.
fn gridField(p: vec3f) -> vec4f {
  let fx = clamp((p.x - P.ox) / P.h - 0.5, 0.0, f32(P.nx) - 1.0001);
  let fy = clamp((p.y - P.oy) / P.h - 0.5, 0.0, f32(P.ny) - 1.0001);
  let i0 = u32(floor(fx));
  let j0 = u32(floor(fy));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);
  var k0: u32;
  var k1: u32;
  var tz: f32;
  if (P.fieldPeriodic != 0u) {
    let fz = wrapf(p.z - P.oz, P.lzF) / P.hz - 0.5;
    let kf = floor(fz);
    tz = fz - kf;
    k0 = u32((i32(kf) + i32(P.nz)) % i32(P.nz));
    k1 = (k0 + 1u) % P.nz;
  } else {
    let fz = clamp((p.z - P.oz) / P.hz - 0.5, 0.0, f32(P.nz) - 1.0001);
    k0 = u32(floor(fz));
    tz = fz - f32(k0);
    k1 = k0 + 1u;
  }
  let a = mix(mix(gridAt(i0, j0, k0), gridAt(i0 + 1u, j0, k0), tx), mix(gridAt(i0, j0 + 1u, k0), gridAt(i0 + 1u, j0 + 1u, k0), tx), ty);
  let b = mix(mix(gridAt(i0, j0, k1), gridAt(i0 + 1u, j0, k1), tx), mix(gridAt(i0, j0 + 1u, k1), gridAt(i0 + 1u, j0 + 1u, k1), tx), ty);
  return mix(a, b, tz);
}
// velMode 2: the 3D (u, v, w, D) table on the field's grid, trilinear (as gridField).
fn velAt(i: u32, j: u32, k: u32) -> vec4f { return vel[i + P.nx * (j + P.ny * k)]; }
fn gridVel(p: vec3f) -> vec4f {
  let fx = clamp((p.x - P.ox) / P.h - 0.5, 0.0, f32(P.nx) - 1.0001);
  let fy = clamp((p.y - P.oy) / P.h - 0.5, 0.0, f32(P.ny) - 1.0001);
  let i0 = u32(floor(fx));
  let j0 = u32(floor(fy));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);
  let fz = wrapf(p.z - P.oz, P.lzF) / P.hz - 0.5;
  let kf = floor(fz);
  let tz = fz - kf;
  let k0 = u32((i32(kf) + i32(P.nz)) % i32(P.nz));
  let k1 = (k0 + 1u) % P.nz;
  let a = mix(mix(velAt(i0, j0, k0), velAt(i0 + 1u, j0, k0), tx), mix(velAt(i0, j0 + 1u, k0), velAt(i0 + 1u, j0 + 1u, k0), tx), ty);
  let b = mix(mix(velAt(i0, j0, k1), velAt(i0 + 1u, j0, k1), tx), mix(velAt(i0, j0 + 1u, k1), velAt(i0 + 1u, j0 + 1u, k1), tx), ty);
  return mix(a, b, tz);
}
// (E_x, E_y, E_z, n_ion) at p.
fn sampleField(p: vec3f) -> vec4f {
  if (P.fieldMode == 1u) {
    let r = length(p.xy);
    let f = axiField(r, p.z);
    let rh = select(vec2f(0.0), p.xy / r, r > 1e-9);
    return vec4f(f.x * rh, f.y, f.z);
  }
  if (P.nSector > 0u) {
    // one sector of the cross-section, rotated into place
    let d = 2.0 * PI / f32(P.nSector);
    let th = atan2(p.y, p.x);
    let k = floor(th / d);
    let c = cos(k * d);
    let sn = sin(k * d);
    let q = vec3f(c * p.x + sn * p.y, -sn * p.x + c * p.y, p.z);
    let f = gridField(q);
    return vec4f(c * f.x - sn * f.y, sn * f.x + c * f.y, f.z, f.w);
  }
  return gridField(p);
}
fn gasVel(p: vec3f) -> vec3f {
  if (P.velMode == 2u) { return gridVel(p).xyz; }
  let r = length(p.xy);
  if (P.velMode == 1u) {
    let v = axiVel(r, p.z);
    let rh = select(vec2f(0.0), p.xy / r, r > 1e-9);
    return vec3f(v.x * rh, v.y);
  }
  return vec3f(0.0, 0.0, P.Umax * pow(max(1.0 - r / P.R, 0.0), 1.0 / 7.0));
}
// Nearest plate: (signed distance, gradient).
fn plateSdf(p: vec3f) -> vec4f {
  var best = vec4f(1e9, 0.0, 0.0, 1.0);
  let r = length(p.xy);
  let rh = select(vec2f(1.0, 0.0), p.xy / r, r > 1e-9);
  for (var m = 0u; m < P.nPlates; m++) {
    let pl = plates[m];
    var dz = p.z - pl.x;
    if (P.lzPlate > 0.0) { dz = dz - P.lzPlate * round(dz / P.lzPlate); }
    let a = pl.w;
    let rin = select(-1e9, pl.y + a, pl.y > 0.0);
    let rout = pl.z - a;
    var dr = 0.0;
    if (r < rin) { dr = r - rin; } else if (r > rout) { dr = r - rout; }
    let l = sqrt(dr * dr + dz * dz);
    let d = l - a;
    if (d < best.x) {
      var g = vec3f(0.0, 0.0, select(-1.0, 1.0, dz >= 0.0));
      if (l > 1e-12) { g = vec3f(dr * rh / l, dz / l); }
      best = vec4f(d, g);
    }
  }
  return best;
}
// Step crosses a plate's mid-plane inside its ring.
fn crossesPlate(p0: vec3f, p1: vec3f) -> bool {
  for (var m = 0u; m < P.nPlates; m++) {
    let pl = plates[m];
    var dz0 = p0.z - pl.x;
    if (P.lzPlate > 0.0) { dz0 = dz0 - P.lzPlate * round(dz0 / P.lzPlate); }
    let dz1 = dz0 + (p1.z - p0.z);
    if (dz0 * dz1 <= 0.0 && dz0 != dz1) {
      let t = dz0 / (dz0 - dz1);
      let r = length(mix(p0.xy, p1.xy, t));
      if (r >= pl.y && r <= pl.z) { return true; }
    }
  }
  return false;
}
// velMode 2: the table's D, damped by van Driest at the tube wall and the plates.
fn eddyTable(p: vec3f) -> f32 {
  let ki = P.uStar / P.nu / 26.0;
  let f = 1.0 - exp(-clamp(P.R - length(p.xy), 0.0, P.R) * ki);
  var D = max(gridVel(p).w, 0.0) * f * f;
  if (P.nPlates > 0u) {
    let g = 1.0 - exp(-max(plateSdf(p).x, 0.0) * ki);
    D = D * g * g;
  }
  return P.dScale * D;
}
// Eddy diffusivity and its gradient: (D, dD/dx, dD/dy, dD/dz), plus the wall/plate distance.
fn eddy(p: vec3f, ps: vec4f) -> vec4f {
  if (P.velMode == 2u) {
    let e = 0.25 * P.hStep;
    let gx = eddyTable(p + vec3f(e, 0.0, 0.0)) - eddyTable(p - vec3f(e, 0.0, 0.0));
    let gy = eddyTable(p + vec3f(0.0, e, 0.0)) - eddyTable(p - vec3f(0.0, e, 0.0));
    let gz = eddyTable(p + vec3f(0.0, 0.0, e)) - eddyTable(p - vec3f(0.0, 0.0, e));
    return vec4f(eddyTable(p) + 1e-12, vec3f(gx, gy, gz) / (2.0 * e));
  }
  let r = length(p.xy);
  let rh = select(vec2f(1.0, 0.0), p.xy / r, r > 1e-9);
  let y = clamp(P.R - r, 0.0, P.R);
  let ki = P.uStar / P.nu / 26.0;
  let e = exp(-y * ki);
  let f = 1.0 - e;
  let base = P.kappa * P.uStar * y * (1.0 - y / P.R);
  let dbase = P.kappa * P.uStar * (1.0 - 2.0 * y / P.R);
  let Dp = base * f * f;
  let dDp = dbase * f * f + base * 2.0 * f * e * ki;   // d/dy, y = R - r
  var D = Dp;
  var gD = vec3f(-dDp * rh, 0.0);
  if (P.nPlates > 0u) {
    let ye = max(ps.x, 0.0);
    let ee = exp(-ye * ki);
    let g = 1.0 - ee;
    D = Dp * g * g;
    gD = gD * g * g + select(vec3f(0.0), Dp * 2.0 * g * ee * ki * ps.yzw, ps.x > 0.0);
  }
  return vec4f(P.dScale * D + 1e-12, P.dScale * gD);
}
// White diffusion charging over dt (exact for s q >= 0; the attractive form explicitly), qr = s q.
fn white(a: f32, qr: f32, n: f32, dt: f32) -> f32 {
  let K = PI * a * a * n * P.cbar;      // e/s at q = 0
  let x = qr * P.lB / a;
  if (x >= 0.0) {
    let u = K * P.lB * dt / a * exp(-x);
    let inc = select(log(1.0 + u), u * (1.0 - 0.5 * u), u < 1e-4);
    return qr + inc * a / P.lB;
  }
  let y = -x;
  let fac = select(y / (1.0 - exp(-y)), 1.0 + 0.5 * y, y < 1e-4);
  return qr + K * fac * dt;
}
// Strang splitting: half a White step, the exact Pauthenier step, half a White step.
fn charge(a: f32, q: f32, E: f32, n: f32, dt: f32) -> f32 {
  // below ~1 ion/m^3 nothing charges; a denormal residue would make tau overflow and tau * 0 a NaN
  if (n <= 1.0) { return q; }
  let diff = (P.flags & ${FLAG.DIFF}u) != 0u;
  var qr = P.s * q;
  if (diff) { qr = white(a, qr, n, 0.5 * dt); }
  let qs = P.cQs * E * a * a;
  let tau = P.tauCoef / (n * P.muIon);
  if ((P.flags & ${FLAG.FIELD}u) != 0u) {
    if (qr >= 0.0 && qr < qs) {
      let t0 = tau * qr / (qs - qr);
      qr = qs * (t0 + dt) / (t0 + dt + tau);
    } else if (qr < 0.0) {
      qr = qr + (qs / tau + 4.0 * abs(qr) / tau) * dt;
    }
  }
  if (diff) { qr = white(a, qr, n, 0.5 * dt); }
  return P.s * qr;
}`,
  body: /* wgsl */ `
if (index >= P.nP) { return; }
var sv = st[index];
if (sv.x != 0u) { return; }
var p4 = pos[index];
var p = p4.xyz;
var q = p4.w;
let ax = aux[index];          // (a, C_c / a, v_settle, w)
let a = ax.x;
var rng = sv.y;
var t = tres[index];
var steps = sv.z;
let cls = sv.w;
let useBins = (P.flags & ${FLAG.BINS}u) != 0u;
var bin = 0xffffffffu;
var binAcc = 0.0;
for (var it = 0u; it < P.nSub; it++) {
  if (steps >= P.maxSteps) { break; }
  let f = sampleField(p);
  let Emag = length(f.xyz);
  let ps = plateSdf(p);
  let r = length(p.xy);
  let dist = min(P.R - r, ps.x);
  let l = max(dist, P.hMin);
  var v = vec3f(0.0);
  var ed = vec4f(0.0);
  if ((P.flags & ${FLAG.FROZEN}u) == 0u) {
    v = gasVel(p);
    // first-order inertial drift: v_p = u - tau_p Du/Dt (tau_p = v_settle / g)
    if ((P.flags & ${FLAG.CENTRI | FLAG.INERTIA}u) != 0u && r > 1e-6) {
      let tau = ax.z / 9.81;
      var acc = vec3f(0.0);
      if ((P.flags & ${FLAG.INERTIA}u) != 0u) {
        let e = 0.5 * P.hStep;
        let jx = (gasVel(p + vec3f(e, 0.0, 0.0)) - gasVel(p - vec3f(e, 0.0, 0.0))) / (2.0 * e);
        let jy = (gasVel(p + vec3f(0.0, e, 0.0)) - gasVel(p - vec3f(0.0, e, 0.0))) / (2.0 * e);
        let jz = (gasVel(p + vec3f(0.0, 0.0, e)) - gasVel(p - vec3f(0.0, 0.0, e))) / (2.0 * e);
        acc = v.x * jx + v.y * jy + v.z * jz;
      } else {
        let ut = (-p.y * v.x + p.x * v.y) / r;
        acc = vec3f(-(ut * ut / r) * p.xy / r, 0.0);
      }
      v = v - tau * acc;
    }
    // no penetration: the gas velocity's normal component into a plate goes linearly to zero at its
    // surface over nearV (the tabulated potential flow only approaches zero half a cell inside it;
    // that leak, with the random walk feeding the stagnation layer, put ~0.4% of neutral mist on each
    // ring plate)
    if (P.nPlates > 0u && ps.x < P.nearV) {
      let vn = dot(v, ps.yzw);
      if (vn < 0.0) { v = v - (1.0 - max(ps.x, 0.0) / P.nearV) * vn * ps.yzw; }
    }
    if ((P.flags & ${FLAG.NODRIFT}u) == 0u) { v = v + P.zCoef * ax.y * q * f.xyz; }
    v.z = v.z + P.gravZ * ax.z;
    if ((P.flags & ${FLAG.NODISP}u) == 0u) { ed = eddy(p, ps); }
  }
  var dt = min(P.dtMax, P.cfl * min(P.hStep, l) / max(length(v), 1e-6));
  // the random step's rms <= cflD l: a Gaussian increment of rms 0.4 l crosses into a surface l away
  // with ~1% probability per step, which deposited ~1% of neutral mist per ring plate
  if (ed.x > 1e-9) { dt = min(dt, (P.cflD * l) * (P.cflD * l) / (2.0 * ed.x)); }
  // charging sub-steps of <= 1e-5 s (at most 16): the split's error is first-step dominated (gate b)
  let nq = u32(clamp(ceil(dt / 1e-5), 1.0, 16.0));
  for (var iq = 0u; iq < nq; iq++) { q = charge(a, q, Emag, f.w, dt / f32(nq)); }
  if (useBins) {
    let b = min(u32(r / P.R * f32(P.nRad)), P.nRad - 1u);
    if (b != bin) {
      if (bin != 0xffffffffu) { binAdd(4u + cls * P.nRad + bin, binAcc); }
      bin = b;
      binAcc = 0.0;
    }
    binAcc = binAcc + ax.w * dt;
  }
  t = t + dt;
  steps = steps + 1u;
  if ((P.flags & ${FLAG.FROZEN}u) != 0u) { continue; }
  var dp = (v + ed.yzw) * dt;
  if (ed.x > 1e-9) {
    let g1 = gauss2(&rng);
    let g2 = gauss2(&rng);
    dp = dp + sqrt(2.0 * ed.x * dt) * vec3f(g1.x, g1.y, g2.x);
  }
  var pn = p + dp;
  // fates
  let rn = length(pn.xy);
  if (rn >= P.R) {
    if ((P.flags & ${FLAG.REFLECT}u) != 0u) {
      pn = vec3f(pn.xy * ((2.0 * P.R - rn) / rn), pn.z);
    } else {
      p = pn;
      sv.x = ${FATE.WALL}u;
      break;
    }
  }
  if (P.nPlates > 0u) {
    if (plateSdf(pn).x < 0.0 || crossesPlate(p, pn)) {
      p = pn;
      sv.x = ${FATE.PLATE}u;
      break;
    }
  }
  if (pn.z < P.z0) { pn.z = 2.0 * P.z0 - pn.z; }
  p = pn;
  if (p.z >= P.z1) {
    sv.x = ${FATE.EXITED}u;
    break;
  }
}
if (useBins && bin != 0xffffffffu) { binAdd(4u + cls * P.nRad + bin, binAcc); }
if (sv.x == 0u && steps < P.maxSteps) { atomicAdd(&bins[0], 1u); }
sv.y = rng;
sv.z = steps;
st[index] = sv;
pos[index] = vec4f(p, q);
tres[index] = t;`,
} as const;

/** GPU charged-mist tracker on frozen fields. */
export class ChargedMist {
  private readonly owned: GPUBuffer[] = [];
  private readonly k: BoundSpecKernel;
  private readonly pos: GPUBuffer;
  private readonly st: GPUBuffer;
  private readonly tres: GPUBuffer;
  private readonly bins: GPUBuffer;
  private readonly nP: number;
  private readonly nBins: number;
  readonly maxSteps: number;
  private readonly substeps: number;

  constructor(private readonly device: GPUDevice, readonly opts: ChargedMistOptions, parcels: ParcelInit, nClasses: number) {
    const o = opts;
    const nP = parcels.x.length;
    this.nP = nP;
    const buf = (bytes: number, label: string) => {
      const b = createStorageBuffer(device, Math.max(16, bytes), 0, label);
      this.owned.push(b);
      return b;
    };
    const upload = (data: Float32Array | Uint32Array, label: string) => {
      const b = buf(data.byteLength, label);
      device.queue.writeBuffer(b, 0, data as unknown as Float32Array<ArrayBuffer>);
      return b;
    };
    const T = o.T ?? 293.15;
    const epsR = o.epsR ?? 80;
    const pf = pipeFlow(o.U, o.R);
    const grid = o.field.kind === "grid" ? o.field : undefined;
    const axiF = o.field.kind === "axi" ? o.field.table : undefined;
    const fieldB = upload(grid ? grid.data : axiF!.data, "mist3/field");
    if (o.velocity3d && (!grid || o.velocity3d.length !== grid.data.length)) throw new Error("ChargedMist: velocity3d needs a grid field of the same size");
    const velB = upload(o.velocity3d ?? (o.velocity ? o.velocity.data : new Float32Array(4)), "mist3/vel");
    const plates = o.plates ?? [];
    const pl = new Float32Array(4 * Math.max(1, plates.length));
    plates.forEach((p, m) => pl.set([p.z, p.rIn, p.rOut, 0.5 * p.thickness], 4 * m));
    const platesB = upload(pl, "mist3/plates");
    // per parcel: (a, C_c / a, v_settle, w)
    const aux = new Float32Array(4 * nP);
    const pos = new Float32Array(4 * nP);
    const st = new Uint32Array(4 * nP);
    let seed = (o.seed ?? 1) >>> 0;
    for (let m = 0; m < nP; m++) {
      const a = parcels.a[m]!;
      const cc = cunningham(a);
      aux.set([a, cc / a, ((2 * RHO_WATER * G_ACC * a * a) / (9 * MU_AIR)) * cc, parcels.w[m]!], 4 * m);
      pos.set([parcels.x[m]!, parcels.y[m]!, parcels.z[m]!, parcels.q[m]! / E_CHARGE], 4 * m);
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      st.set([FATE.ALIVE, seed ^ (m * 2654435761), 0, parcels.cls[m]!], 4 * m);
    }
    const auxB = upload(aux, "mist3/aux");
    this.pos = upload(pos, "mist3/pos");
    this.st = upload(st, "mist3/st");
    this.tres = upload(new Float32Array(nP), "mist3/tres");
    const nRad = o.radialBins ?? 0;
    this.nBins = nRad * nClasses;
    this.bins = upload(new Float32Array(4 + Math.max(4, this.nBins)), "mist3/bins");
    this.maxSteps = o.maxSteps ?? 200000;
    this.substeps = o.substeps ?? 64;
    let flags = 0;
    if (o.charging?.field ?? true) flags |= FLAG.FIELD;
    if (o.charging?.diffusion ?? true) flags |= FLAG.DIFF;
    if (o.frozen) flags |= FLAG.FROZEN;
    if (o.reflectWall) flags |= FLAG.REFLECT;
    if (o.noDispersion) flags |= FLAG.NODISP;
    if (o.noDrift) flags |= FLAG.NODRIFT;
    if (nRad > 0) flags |= FLAG.BINS;
    if (o.inertia === "centripetal") flags |= FLAG.CENTRI;
    if (o.inertia === "full") flags |= FLAG.INERTIA;
    const g = grid?.geom;
    const hStep = Math.min(g ? Math.min(g.h, g.hz) : Math.min(axiF!.dr, axiF!.dz), o.velocity && !o.velocity3d ? Math.min(o.velocity.dr, o.velocity.dz) : Infinity);
    const kern = defineKernel(device, STEP);
    const u = kern.createUniform("P", {
      nx: g?.nx ?? 1, ny: g?.ny ?? 1, nz: g?.nz ?? 1, nP,
      nSub: this.substeps, fieldMode: grid ? 0 : 1, fieldPeriodic: grid?.periodic ? 1 : 0, velMode: o.velocity3d ? 2 : o.velocity ? 1 : 0,
      nrF: axiF?.nr ?? 1, nzF: axiF?.nz ?? 1, nrV: o.velocity?.nr ?? 1, nzV: o.velocity?.nz ?? 1,
      nPlates: plates.length, flags, nRad, nSector: grid?.sectors ?? 0,
      seed: o.seed ?? 1, maxSteps: this.maxSteps, pad0: 0, pad1: 0,
      nearV: o.noPenetration ?? (o.velocity3d ? 0 : o.velocity ? 3 * Math.max(o.velocity.dr, o.velocity.dz) : 0), pad3: 0, pad4: 0, pad5: 0,
      h: g?.h ?? 1, hz: g?.hz ?? 1, ox: g?.origin[0] ?? 0, oy: g?.origin[1] ?? 0,
      oz: g?.origin[2] ?? 0, lzF: g ? g.nz * g.hz : 1, R: o.R, Umax: pf.Umax,
      uStar: pf.uStar, nu: NU_AIR, z0: o.z0, z1: o.z1,
      dtMax: o.dtMax ?? 1e-3, cfl: o.cfl ?? 0.4, muIon: o.mobility, s: o.polarity,
      cQs: ((4 * Math.PI * EPS0) / E_CHARGE) * ((3 * epsR) / (epsR + 2)), lB: bjerrum(T), cbar: ionMeanSpeed(T), zCoef: E_CHARGE / (6 * Math.PI * MU_AIR),
      drF: axiF?.dr ?? 1, dzF: axiF?.dz ?? 1, drV: o.velocity?.dr ?? 1, dzV: o.velocity?.dz ?? 1,
      dScale: o.dScale ?? 1, hMin: o.hMin ?? 2e-5, lzPlate: o.platePeriod ?? 0, gravZ: (o.gravityZ ?? -1),
      tauCoef: (4 * EPS0) / E_CHARGE, hStep, kappa: KAPPA, cflD: o.cflDiffusion ?? 0.1,
    });
    this.owned.push(u);
    this.k = kern.bind({ P: u, field: fieldB, vel: velB, plates: platesB, aux: auxB, pos: this.pos, st: this.st, tres: this.tres, bins: this.bins } as never, "mist3/step") as BoundSpecKernel;
  }

  /** Advances until every parcel has a fate (or maxSteps), `batch` dispatches between alive counts. */
  async run(batch = 8, log?: (alive: number, dispatches: number) => void): Promise<ChargedMistResult> {
    const t0 = performance.now();
    let dispatches = 0;
    const cap = Math.ceil(this.maxSteps / this.substeps) + 1;
    for (;;) {
      const enc = this.device.createCommandEncoder();
      for (let b = 0; b < batch; b++) {
        if (b === batch - 1) enc.clearBuffer(this.bins, 0, 16);
        const pass = enc.beginComputePass();
        this.k.runLinear(pass, this.nP);
        pass.end();
      }
      this.device.queue.submit([enc.finish()]);
      dispatches += batch;
      const [c] = await readBuffers(this.device, [{ buffer: this.bins, byteLength: 16 }], "u32");
      const alive = c![0]!;
      log?.(alive, dispatches);
      if (alive === 0 || dispatches > cap) break;
    }
    return this.read(performance.now() - t0);
  }

  private async read(ms: number): Promise<ChargedMistResult> {
    const n = this.nP;
    const [pos, tres, bins] = await readBuffers(this.device, [
      { buffer: this.pos, byteLength: 16 * n }, { buffer: this.tres, byteLength: 4 * n }, { buffer: this.bins, byteLength: 4 * (4 + Math.max(4, this.nBins)) },
    ]);
    const [st] = await readBuffers(this.device, [{ buffer: this.st, byteLength: 16 * n }], "u32");
    const x = new Float32Array(n), y = new Float32Array(n), z = new Float32Array(n), q = new Float32Array(n);
    const state = new Uint32Array(n), steps = new Uint32Array(n);
    for (let m = 0; m < n; m++) {
      x[m] = pos![4 * m]!; y[m] = pos![4 * m + 1]!; z[m] = pos![4 * m + 2]!; q[m] = pos![4 * m + 3]! * E_CHARGE;
      state[m] = st![4 * m]!; steps[m] = st![4 * m + 2]!;
    }
    return { x, y, z, q, state, steps, tRes: tres!, bins: this.nBins ? bins!.slice(4, 4 + this.nBins) : undefined, ms };
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}

/** Cell-centred (E_x, E_y, E_z, n_ion) from a solved potential on an electrostatics system: the
 * second-order one-sided-weighted difference across each axis, a cut link's neighbour value being the
 * electrode potential at the crossing (so the field at a sheet electrode is not smeared across it).
 * Solid cells take the mean of their gas neighbours (a few dilation passes), so trilinear sampling
 * next to an electrode does not mix in zeros. `potentials`: each electrode's actual potential (V).
 * `ionDensity` (m^-3, per cell) is copied into w. */
export function fieldFromPotential(sys: ElectroSystem, phi: Float32Array, potentials: number[], ionDensity?: Float32Array): Float32Array {
  const { nx, ny, nz, h, hz } = sys.geom;
  const n = nx * ny * nz;
  const out = new Float32Array(4 * n);
  const cutAt = new Map<number, { dist: number; e: number }>();
  const C = sys.cuts;
  for (let m = 0; m < C.count; m++) {
    const key = (C.cell[m]! * 3 + C.axis[m]!) * 2 + (C.sign[m]! > 0 ? 1 : 0);
    const prev = cutAt.get(key);
    if (!prev || C.dist[m]! < prev.dist) cutAt.set(key, { dist: C.dist[m]!, e: C.electrode[m]! });
  }
  const len = [h, h, hz];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    if (!sys.gas[c]) continue;
    const ijk = [i, j, k];
    const dims = [nx, ny, nz];
    for (let ax = 0; ax < 3; ax++) {
      const side = (sgn: number): [number, number] | null => {
        const cut = cutAt.get((c * 3 + ax) * 2 + (sgn > 0 ? 1 : 0));
        if (cut) return [potentials[cut.e]!, cut.dist];
        const nb = ijk.slice();
        nb[ax] = (nb[ax]! + sgn + dims[ax]!) % dims[ax]!;
        const q = nb[0]! + nx * (nb[1]! + ny * nb[2]!);
        if (!sys.gas[q]) return null;
        return [phi[q]!, len[ax]!];
      };
      const p = side(+1), m = side(-1);
      const fc = phi[c]!;
      let d = 0;
      if (p && m) d = ((p[0] - fc) * (m[1] / p[1]) + (fc - m[0]) * (p[1] / m[1])) / (p[1] + m[1]);
      else if (p) d = (p[0] - fc) / p[1];
      else if (m) d = (fc - m[0]) / m[1];
      out[4 * c + ax] = -d;
    }
    out[4 * c + 3] = ionDensity ? ionDensity[c]! : 0;
  }
  // fill solid cells from their gas (or already filled) neighbours
  const filled = Uint8Array.from(sys.gas);
  for (let pass = 0; pass < 4; pass++) {
    const add: number[] = [];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      if (filled[c]) continue;
      const acc = [0, 0, 0, 0];
      let cnt = 0;
      for (const [di, dj, dk] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const) {
        const ii = i + di, jj = j + dj, kk = (k + dk + nz) % nz;
        if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
        const q = ii + nx * (jj + ny * kk);
        if (!filled[q]) continue;
        for (let a = 0; a < 4; a++) acc[a]! += out[4 * q + a]!;
        cnt++;
      }
      if (cnt) { add.push(c); for (let a = 0; a < 4; a++) out[4 * c + a] = acc[a]! / cnt; }
    }
    for (const c of add) filled[c] = 1;
  }
  return out;
}

/** Well-mixed inlet (uniform concentration, so parcels cross the inlet with density u(r) r dr), as
 * ehd_particles.Parcels.uniform_inlet, at uniform azimuth. `uOf(r)` the inlet axial velocity. */
export function uniformInlet(radii: number[], numberFlows: number[], perClass: number, R: number, z0: number, uOf: (r: number) => number, seed = 1, q0?: number[]): ParcelInit {
  const ng = 2001;
  const rg = Array.from({ length: ng }, (_, i) => (R * i) / (ng - 1));
  const cdf = new Float64Array(ng);
  for (let i = 1; i < ng; i++) cdf[i] = cdf[i - 1]! + uOf(rg[i]!) * rg[i]! + uOf(rg[i - 1]!) * rg[i - 1]!;
  for (let i = 0; i < ng; i++) cdf[i] = cdf[i]! / cdf[ng - 1]!;
  let s = seed >>> 0;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  const n = radii.length * perClass;
  const out: ParcelInit = { x: new Float32Array(n), y: new Float32Array(n), z: new Float32Array(n), q: new Float32Array(n), a: new Float32Array(n), w: new Float32Array(n), cls: new Uint32Array(n) };
  let m = 0;
  radii.forEach((a, c) => {
    for (let k = 0; k < perClass; k++, m++) {
      const u = rnd();
      let lo = 0, hi = ng - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cdf[mid]! <= u) lo = mid; else hi = mid; }
      const t = (u - cdf[lo]!) / Math.max(cdf[hi]! - cdf[lo]!, 1e-300);
      const r = 0.999 * (rg[lo]! + t * (rg[hi]! - rg[lo]!));
      const th = 2 * Math.PI * rnd();
      out.x[m] = r * Math.cos(th); out.y[m] = r * Math.sin(th); out.z[m] = z0;
      out.q[m] = q0 ? q0[c]! : 0; out.a[m] = a; out.w[m] = numberFlows[c]! / perClass; out.cls[m] = c;
    }
  });
  return out;
}
