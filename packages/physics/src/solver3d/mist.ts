// Mist sections for Solver3D: Eulerian two-moment bins (number N_k and liquid mass M_k per kg of dry
// air, k < 4), the port of spray_cfd's mist (stonelab/spray_cfd.py, solve_scalars' mist operators).
// Once per gas step, after the parcels:
//   transport  first-order upwind, forward Euler (CFL <= 1 at the gas step), with the gas face velocity
//              plus each bin's drift: settling (terminal_velocity of the bin's mean radius M/N along g;
//              in an updraft no faster than 0.8 of the gas, spray_cfd's sublayer rule) and
//              thermophoresis -K_th nu grad(T) / T (Talbot 1980) on the molecular gradient; turbulent
//              diffusion nu_t / Sc_t; inflow at the inlet bins' state, upwind outflow;
//   walls      a closed face deposits M at the Wood (1981) turbulent deposition velocity (with the
//              friction velocity u*), plus the drift toward the wall -- spray_cfd's wall-cell sink and
//              phoretic wall flux; the mass goes to the wall (the film);
//   exchange   each bin with the vapour, md = ge (w - ws_eff) per drop at the bin's wet bulb (ge the
//              vapour conductance over 1 + beta), implicit in w per cell (w relaxes toward the bins'
//              equilibrium), the latent heat into T; a bin that evaporates loses its drops with its mass.
// Scavenging by spray drops is done by the parcels (parcels.ts): each parcel takes the mist its
// drops sweep up (spray_cfd's collection efficiency) into its own mass, and the mist loses it --
// conservative, and it follows the collectors' fate by construction.
// Condensation fog on CCN (spray_cfd fog_model "kohler", stonelab.ccn): `MistConfig.fog` adds a
// second field of the same layout, the fog section. Per cell N = (N_fog, V_dry, kappa V_dry, N_ccn)
// and M = (M_fog, 0, 0, 0): the fog drops with their dry volume and kappa-volume, which move with
// them (settling, phoresis, deposition, scavenging by the parcels), and the interstitial CCN, which
// move with the gas only. Its exchange kernel activates the CCN whose kappa-Koehler critical
// supersaturation is below the local one (lowest first, within tauAct) at their critical radius
// (capped at 1 um), and grows / evaporates the fog drops at the Maxwell-Mason rate with Fuchs kinetic
// corrections against solute + Kelvin equilibrium, implicit in w with the latent heat's feedback on
// w_sat (supersaturation relaxes at the physical rate; nothing is clipped).
// Not ported (yet): diffusiophoresis / Stefan drift toward a condensing wall, interception in the
// sublayer, fog_subgrid "mixing_line".

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import { atomicAddF32 } from "webgpu-compute-kit";
import { MASK } from "./geometry.js";
import { commonWgsl, FLOW_PARAMS, WG } from "./kernels.js";
import { lognormalBins } from "./parcels.js";
import { rhoDry, THERMO, THERMO_WGSL } from "./thermo.js";

export interface MistConfig {
  /** Inlet liquid water content (kg/m^3), mass-median diameter (m), gsd; equal-mass bins. */
  lwc: number;
  mmd: number;
  gsd?: number;
  bins?: number;
  /** Initial state: as the inlet (default) or empty. */
  initial?: "inlet" | "empty";
  /** Friction velocity for the wall deposition (m/s). */
  uStar: number;
  phoresis?: boolean;
  /** Inlet gas state for the inlet bins' per-kg-dry-air values. */
  inletT: number;
  inletW: number;
  /** Scalar slots of T and w in the gas bank. */
  slotT: number;
  slotW: number;
  sct?: number;
  /** Condensation fog on CCN (spray_cfd fog_model "kohler"); absent: no fog (the plain tier). */
  fog?: FogConfig | null;
}

export interface FogConfig {
  /** Dry-aerosol lognormal modes [N per cm^3 at the inlet state, dry r_g (m), sigma_g, kappa], at most 4.
   * Default: stonelab.ccn.CT_EXHAUST_MODES (Jaenicke 1993 rural continental x 0.8, kappa 0.3). */
  modes?: [number, number, number, number][];
  /** Activation relaxation time (s). */
  tauAct?: number;
  /** Mass accommodation coefficient. */
  alphaC?: number;
}

/** stonelab.ccn.CT_EXHAUST_MODES: jaenicke("rural", 0.8), kappa 0.3. */
export const CT_EXHAUST_MODES: [number, number, number, number][] = [
  [6650 * 0.8, 0.015 * 0.5e-6, 10 ** 0.225, 0.3],
  [147 * 0.8, 0.054 * 0.5e-6, 10 ** 0.557, 0.3],
  [1990 * 0.8, 0.084 * 0.5e-6, 10 ** 0.266, 0.3],
];

const FOG_PARAMS = uniformStruct([
  ["slotT", "u32"],
  ["slotW", "u32"],
  ["nModes", "u32"],
  ["pad0", "u32"],
  ["tauAct", "f32"],
  ["alphaC", "f32"],
  ["N0", "f32"],
  ["pad1", "f32"],
  ["m0", "vec4f"],
  ["m1", "vec4f"],
  ["m2", "vec4f"],
  ["m3", "vec4f"],
] as const);

const M_PARAMS = uniformStruct([
  ["nBins", "u32"],
  ["slotT", "u32"],
  ["slotW", "u32"],
  ["phoresis", "u32"],
  ["Nin", "vec4f"],
  ["Min", "vec4f"],
  ["uStar", "f32"],
  ["sctInv", "f32"],
  ["filmNtheta", "u32"],
  ["pad1", "f32"],
] as const);

function transportSpec(sdf: string, fog = false) {
  // The fog field: every component drifts and deposits with the fog drops' radius except N_ccn (w).
  const FM = fog ? " * FOGMASK" : "";
  return {
    label: fog ? "solver3d/fog/transport" : "solver3d/mist/transport",
    workgroupSize: WG,
    bindings: {
      P: { uniform: FLOW_PARAMS, structName: "FlowParams" },
      Mp: { uniform: M_PARAMS, structName: "MistParams" },
      mask: { storage: "array<u32>" },
      vin: { storage: "array<vec4f>" },
      scl: { storage: "array<vec4f>" },
      nut: { storage: "array<f32>" },
      mistIn: { storage: "array<vec4f>" },
      mistOut: { storage: "array<vec4f>", access: "read_write" },
      flux: { storage: "array<atomic<u32>>", access: "read_write" },
      wallMist: { storage: "array<atomic<u32>>", access: "read_write" },
      sink: { storage: "array<u32>", access: "read_write" },
    },
    preamble: commonWgsl(sdf) + THERMO_WGSL + `
${atomicAddF32("flux", "fluxAdd")}
${atomicAddF32("wallMist", "wallAdd")}
fn Vc(a: u32, p: vec3i) -> f32 { return vin[cidx(p)][a]; }
fn known(p: vec3i) -> bool { return (mask[cidx(p)] & ${MASK.CENTRE}u) != 0u; }
fn NB(p: vec3i) -> vec4f { return mistIn[2u * cidx(p)]; }
fn MB(p: vec3i) -> vec4f { return mistIn[2u * cidx(p) + 1u]; }
// The bins' mean radius, within the section model's range (a bin with mass but next to no drops --
// after condensation onto a nearly empty bin -- must not read as one giant drop: spray_cfd caps its fog
// section the same way).
fn radius(n: vec4f, m: vec4f) -> vec4f { return clamp(pow(m / max(n, vec4f(1e-30)) / (RHO_LW * 4.18879020), vec4f(1.0 / 3.0)), vec4f(1e-8), vec4f(1e-4)); }
${fog ? "const FOGMASK = vec4f(1.0, 1.0, 1.0, 0.0);" : ""}
fn settle(a: vec4f, rhoG: f32) -> vec4f {
  return vec4f(terminalVelocity(a.x, rhoG), terminalVelocity(a.y, rhoG), terminalVelocity(a.z, rhoG), terminalVelocity(a.w, rhoG));
}
`,
    body: /* wgsl */ `
if (index >= P.n) { return; }
let m0 = mask[index];
let n0 = mistIn[2u * index];
let mm0 = mistIn[2u * index + 1u];
if ((m0 & ${MASK.CENTRE}u) == 0u) { mistOut[2u * index] = vec4f(0.0); mistOut[2u * index + 1u] = vec4f(0.0); return; }
let p = ijk(index);
let s = scl[index];
let T = s[Mp.slotT];
let w = s[Mp.slotW];
let rd = rhoDry(T, w);
let rhoG = rd * (1.0 + w);
let nuG = MU_G / rhoG;
let gmag = max(length(P.gravity), 1e-12);
let gdir = P.gravity / gmag;
let a0 = ${fog ? "vec4f(radius(n0, mm0).x)" : "radius(n0, mm0)"};
var dN = vec4f(0.0);
var dM = vec4f(0.0);
for (var b = 0u; b < 3u; b++) {
  let eb = unit(b);
  let hb = spacing()[b];
  for (var side = 0; side < 2; side++) {
    let sg = select(-1.0, 1.0, side == 1);
    let q = p + select(-eb, eb, side == 1);
    let fIdx = select(p, q, side == 1);                 // the face is the lower face of fIdx
    let mf = mask[cidx(fIdx)];
    let ug = Vc(b, fIdx);                               // + toward +b
    let openFace = isOpen(b, mf) && !(b == 2u && (mf & ${MASK.INFLOW | MASK.GHOST}u) != 0u);
    // drift (toward +b): settling along g (no faster than 0.8 of an opposing gas speed), thermophoresis
    var vs = settle(a0, rhoG) * gmag / 9.81 * gdir[b];
    if (b == 2u && ug * gdir[b] < 0.0) { vs = sign(gdir[b]) * min(abs(vs), vec4f(0.8 * abs(ug))); }
    var vth = vec4f(0.0);
    if (Mp.phoresis != 0u && known(q)) {
      let Tq = scl[cidx(q)][Mp.slotT];
      let gT = sg * (Tq - T) / hb;
      let lam = MU_G / P_ATM * sqrt(PI * R_U * (T + 273.15) / (2.0 * 0.02897));
      vth = -vec4f(thermophoreticK(a0.x, lam), thermophoreticK(a0.y, lam), thermophoreticK(a0.z, lam), thermophoreticK(a0.w, lam)) * nuG * gT / (T + 273.15);
    }
    let drift = (vs + vth)${FM};
    if (b == 2u && (mf & ${MASK.INFLOW}u) != 0u && side == 0) {
      // inflow: the inlet bins at the inflow speed (drift neglected across the inlet)
      dN += max(ug, 0.0) * Mp.Nin / hb;
      dM += max(ug, 0.0) * Mp.Min / hb;
      continue;
    }
    if (b == 2u && side == 1 && (mf & ${MASK.GHOST}u) != 0u) {
      // outlet: upwind outflow of this cell
      let un = max(vec4f(ug) + drift, vec4f(0.0));
      dN -= un * n0 / hb;
      dM -= un * mm0 / hb;
      let A = P.h * P.h;
      // Per outlet column and bin (summed in f64 on readback): one f32 total took increments below
      // half its ulp once it had grown (~1e-11 kg per cell-step against ~1e-3 kg) and lost them.
      let col = u32(p.x) + P.nx * u32(p.y);
      for (var k = 0u; k < 4u; k++) { fluxAdd(4u * col + k, un[k] * mm0[k] * rd * A * P.dt); }
      continue;
    }
    if (openFace && known(q)) {
      let un = vec4f(ug) + drift;            // velocity through the face, toward +b
      let outward = un * sg;                 // + leaving this cell
      let nq = NB(q);
      let mq = MB(q);
      let upN = select(nq, n0, outward > vec4f(0.0));
      let upM = select(mq, mm0, outward > vec4f(0.0));
      let nuT = 0.5 * (nut[index] + nut[cidx(q)]) * Mp.sctInv;
      dN += (-outward * upN + nuT * (nq - n0) / hb) / hb;
      dM += (-outward * upM + nuT * (mq - mm0) / hb) / hb;
    } else {
      // a wall face: Wood deposition plus the drift toward the wall
      let toward = max(drift * sg, vec4f(0.0));
      let vd = vec4f(woodDeposition(a0.x, Mp.uStar, nuG), woodDeposition(a0.y, Mp.uStar, nuG), woodDeposition(a0.z, Mp.uStar, nuG), woodDeposition(a0.w, Mp.uStar, nuG))${FM} + toward;
      dN -= vd * n0 / hb;
      dM -= vd * mm0 / hb;
      let A = select(P.h * P.hz, P.h * P.h, b == 2u);
      let kz = u32(clamp(f32(p.z), 0.0, f32(P.nz - 1u)));
      let dm = dot(vd * mm0, vec4f(1.0)) * rd * A * P.dt;
      if (Mp.filmNtheta > 0u) {
        // into the wall film cell at this azimuth (mass, and its enthalpy at the gas temperature)
        let c = centre(p);
        let th = atan2(c.y, c.x) + select(0.0, 6.28318530718, atan2(c.y, c.x) < 0.0);
        let jb = min(u32(th / 6.28318530718 * f32(Mp.filmNtheta)), Mp.filmNtheta - 1u);
        let fb = jb + Mp.filmNtheta * kz;
        wallAdd(4u * fb, dm);
        wallAdd(4u * fb + 1u, dm * 4186.0 * T);
      } else {
        wallAdd(kz, dm);
      }
    }
  }
}
// The divergence correction (a uniform field stays uniform) is in the gas face velocities' sum.
var divu = 0.0;
for (var b = 0u; b < 3u; b++) { divu += (Vc(b, p + unit(b)) - Vc(b, p)) * P.invh[b]; }
// The spray's scavenging this step (parcels.ts: mass and number per kg dry air, f32 bits), zeroed.
var sk: array<f32, 8>;
for (var k = 0u; k < 8u; k++) { sk[k] = bitcast<f32>(sink[8u * index + k]); sink[8u * index + k] = 0u; }
let nn = max(n0 + P.dt * (dN + n0 * divu) - vec4f(sk[4], sk[5], sk[6], sk[7]), vec4f(0.0));
let mn = max(mm0 + P.dt * (dM + mm0 * divu) - vec4f(sk[0], sk[1], sk[2], sk[3]), vec4f(0.0));
mistOut[2u * index] = select(vec4f(0.0), nn, vec4f(f32(Mp.nBins)) > vec4f(0.0, 1.0, 2.0, 3.0));
mistOut[2u * index + 1u] = select(vec4f(0.0), mn, vec4f(f32(Mp.nBins)) > vec4f(0.0, 1.0, 2.0, 3.0));`,
  } as const;
}

/** Condensation / evaporation of the bins against the vapour, implicit in w per cell. */
function exchangeSpec() {
  return {
    label: "solver3d/mist/exchange",
    workgroupSize: WG,
    bindings: {
      P: { uniform: FLOW_PARAMS, structName: "FlowParams" },
      Mp: { uniform: M_PARAMS, structName: "MistParams" },
      mask: { storage: "array<u32>" },
      scl: { storage: "array<vec4f>", access: "read_write" },
      mist: { storage: "array<vec4f>", access: "read_write" },
    },
    preamble: THERMO_WGSL,
    body: /* wgsl */ `
if (index >= P.n) { return; }
if ((mask[index] & ${MASK.CENTRE}u) == 0u) { return; }
var s = scl[index];
let T = s[Mp.slotT];
let w = s[Mp.slotW];
var N = mist[2u * index];
var M = mist[2u * index + 1u];
let rd = rhoDry(T, w);
let D = vaporDiffusivity(T);
var csum = 0.0;
var cws = 0.0;
var c: array<f32, 4>;
var wse: array<f32, 4>;
for (var k = 0u; k < Mp.nBins; k++) {
  c[k] = 0.0;
  if (N[k] <= 0.0 || M[k] <= 0.0) { continue; }
  let a = clamp(pow(M[k] / N[k] / (RHO_LW * 4.18879020), 1.0 / 3.0), 1e-8, 1e-4);
  let vt = terminalVelocity(a, rd * (1.0 + w));
  let ns = transferNumbers(a, vt, rd);
  let Td = wetBulb(a, 0.0, T, w, ns.x, ns.y, 4, T - 0.1);
  let md = dropRates(a, 0.0, Td, T, w, ns.x, ns.y).x;
  let g = 2.0 * PI * a * ns.y * D * rd;
  let beta = latentHeat(Td) * dpSatdT(Td) / (R_V * (Td + 273.15)) / rd * g / (2.0 * PI * a * ns.x * K_G);
  let ge = g / (1.0 + beta);
  wse[k] = w - md / max(ge, 1e-30);           // md = ge (w - ws_eff)
  c[k] = N[k] * ge;                           // 1/s per unit w, per kg dry air
  csum += c[k];
  cws += c[k] * wse[k];
}
if (csum <= 0.0) { return; }
// Implicit in w: w' = (w + dt sum c ws) / (1 + dt sum c); each bin takes dt c (w' - ws).
let wn = (w + P.dt * cws) / (1.0 + P.dt * csum);
var dwTot = 0.0;
for (var k = 0u; k < Mp.nBins; k++) {
  if (c[k] <= 0.0) { continue; }
  var dm = P.dt * c[k] * (wn - wse[k]);
  if (dm < -M[k]) { dm = -M[k]; }
  M[k] = M[k] + dm;
  if (M[k] <= 1e-15 || N[k] <= 0.0) { N[k] = 0.0; M[k] = 0.0; }
  dwTot -= dm;
}
// A bin keeps its drop number as it grows or shrinks, until its mass is gone.
s[Mp.slotW] = w + dwTot;
s[Mp.slotT] = T + latentHeat(T) * (-dwTot) / (CP_A + w * CP_V);
scl[index] = s;
mist[2u * index] = N;
mist[2u * index + 1u] = M;`,
  } as const;
}

/** The fog section against the vapour, per cell: CCN activation (ccn.activated, spray_cfd._activate),
 * then kinetic growth / evaporation (ccn.fog_exchange). Field layout: see the header. */
function fogExchangeSpec() {
  return {
    label: "solver3d/fog/exchange",
    workgroupSize: WG,
    bindings: {
      P: { uniform: FLOW_PARAMS, structName: "FlowParams" },
      F: { uniform: FOG_PARAMS, structName: "FogParams" },
      mask: { storage: "array<u32>" },
      scl: { storage: "array<vec4f>", access: "read_write" },
      mist: { storage: "array<vec4f>", access: "read_write" },
    },
    preamble: THERMO_WGSL + /* wgsl */ `
const DELTA_V = 1.096e-7;
const DELTA_T = 2.16e-7;
const ALPHA_T = 0.96;
const M_A = 0.02897;
const R_ACT_MAX = 1e-6;
const A_FOG_MIN = 1e-8;
const V43 = 4.18879020;
// erfc, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
fn erfcA(x: f32) -> f32 {
  let z = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * exp(-z * z);
  return select(2.0 - y, y, x >= 0.0);
}
fn kelvinA(T: f32) -> f32 { return 2.0 * surfaceTension(T) * M_W / (RHO_LW * R_U * (T + 273.15)); }
fn wSat(T: f32) -> f32 { let p = pSat(T); return 0.622 * p / (P_ATM - p); }
fn modeOf(m: u32) -> vec4f {
  switch (m) {
    case 0u: { return F.m0; }
    case 1u: { return F.m1; }
    case 2u: { return F.m2; }
    default: { return F.m3; }
  }
}
`,
    body: /* wgsl */ `
if (index >= P.n) { return; }
if ((mask[index] & ${MASK.CENTRE}u) == 0u) { return; }
var s = scl[index];
var T = s[F.slotT];
var w = s[F.slotW];
var Nv = mist[2u * index];          // (N_fog, V_dry, kappa V_dry, N_ccn) per kg dry air
var M = mist[2u * index + 1u];      // (M_fog, 0, 0, 0)
let cp = CP_A + w * CP_V;
// ---- activation: the CCN with s_c < s go first; the excess over N0 (1 - F(s)) joins the fog within tauAct
let sup = w / wSat(T) - 1.0;
if (sup > 0.0) {
  let A = kelvinA(T);
  let l1s = log(1.0 + sup);
  var Na = 0.0;
  var Va = 0.0;
  var KVa = 0.0;
  var mw = 0.0;
  for (var m = 0u; m < F.nModes; m++) {
    let md = modeOf(m);                       // (N per kg dry air, r_g, ln sigma_g, kappa)
    let rdc = pow(4.0 * A * A * A / (27.0 * md.w * l1s * l1s), 1.0 / 3.0);
    let x = log(rdc / md.y) / (1.41421356 * md.z);
    let n1 = md.x * 0.5 * erfcA(x);
    let v1 = md.x * 0.5 * erfcA(x - 3.0 * md.z / 1.41421356) * (V43 * md.y * md.y * md.y * exp(4.5 * md.z * md.z));
    Na += n1;
    Va += v1;
    KVa += v1 * md.w;
    if (n1 > 0.0) {
      // liquid at the critical radius, capped (a large CCN joins at a kinetically limited size)
      let rd1 = pow(v1 / n1 / V43, 1.0 / 3.0);
      let rc1 = min(sqrt(3.0 * md.w * rd1 * rd1 * rd1 / A), max(R_ACT_MAX, 1.001 * rd1));
      mw += n1 * RHO_LW * V43 * max(rc1 * rc1 * rc1 - rd1 * rd1 * rd1, 0.0);
    }
  }
  let floorN = F.N0 - Na;
  if (Nv.w > floorN && Na > 0.0) {
    let dN = (Nv.w - floorN) * P.dt / (P.dt + F.tauAct);
    let v = Va / Na;
    let kap = select(0.3, KVa / Va, Va > 0.0);
    let dm = dN * mw / Na;
    Nv = Nv + vec4f(dN, dN * v, dN * v * kap, -dN);
    M.x += dm;
    w -= dm;
    T += latentHeat(T) * dm / cp;
  }
}
// ---- growth / evaporation: Maxwell-Mason with Fuchs corrections against kappa-Koehler S_eq
if (Nv.x > 0.0) {
  let rdf = max(pow(Nv.y / Nv.x / V43, 1.0 / 3.0), 1e-9);
  let kap = clamp(select(0.3, Nv.z / Nv.y, Nv.y > 0.0), 1e-3, 2.0);
  let r = max(clamp(pow(max(M.x, 0.0) / Nv.x / (RHO_LW * V43), 1.0 / 3.0), 1e-8, 1e-4), 1.001 * rdf);
  let r3 = r * r * r;
  let d3 = rdf * rdf * rdf;
  let Seq = (r3 - d3) / max(r3 - d3 * (1.0 - kap), 1e-35) * exp(kelvinA(T) / r);
  let TK = T + 273.15;
  let rhoA = rhoDry(T, w) * (1.0 + w);
  let D = vaporDiffusivity(T);
  let Dp = D / (r / (r + DELTA_V) + D / (r * F.alphaC) * sqrt(2.0 * PI * M_W / (R_U * TK)));
  let Kp = K_G / (r / (r + DELTA_T) + K_G / (r * ALPHA_T * rhoA * CP_A) * sqrt(2.0 * PI * M_A / (R_U * TK)));
  let L = latentHeat(T);
  let ps = pSat(T);
  let Fd = R_V * TK / (Dp * ps);
  let Fk = (L / (R_V * TK) - 1.0) * L / (Kp * TK);
  let ws = 0.622 * ps / (P_ATM - ps);
  let ge = 4.0 * PI * r / (Fd + Fk) / max(ws, 1e-12);      // kg/s per drop per unit w
  let wse = Seq * ws;
  let wsT = Seq * dpSatdT(T) * 0.622 * P_ATM / ((P_ATM - ps) * (P_ATM - ps));
  let k = wsT * L / cp;                                     // w_sat's rise with the latent heat released
  let c = Nv.x * ge;
  // implicit in w with that feedback: (w' - w) / dt = -c (w' - wse - k (w - w'))
  let wn = (w + P.dt * c * (wse + k * w)) / (1.0 + P.dt * c * (1.0 + k));
  var dm = w - wn;
  if (dm < -M.x) { dm = -M.x; }
  M.x += dm;
  w -= dm;
  T += L * dm / cp;
  // haze drops below A_FOG_MIN are gone, with their dry volume
  let Nc = min(Nv.x, max(M.x, 0.0) / (RHO_LW * V43 * A_FOG_MIN * A_FOG_MIN * A_FOG_MIN));
  let keep = Nc / Nv.x;
  Nv = vec4f(Nc, Nv.y * keep, Nv.z * keep, Nv.w);
  if (Nc <= 0.0) { M.x = 0.0; }
}
s[F.slotW] = w;
s[F.slotT] = T;
scl[index] = s;
mist[2u * index] = Nv;
mist[2u * index + 1u] = M;`,
  } as const;
}

export class MistField {
  readonly bins: number;
  readonly d0: number[];
  readonly Nin: number[];
  readonly Min: number[];
  readonly buf: [GPUBuffer, GPUBuffer];
  readonly flux: GPUBuffer;
  readonly wallMist: GPUBuffer;
  readonly sink: GPUBuffer;
  /** Byte offset of this field in its (possibly shared) state and sink buffers. */
  readonly offset: number;
  private cur: 0 | 1 = 0;
  private readonly transport: BoundSpecKernel[][];
  private readonly exchange: BoundSpecKernel[][];
  private readonly owned: GPUBuffer[] = [];

  constructor(
    private readonly device: GPUDevice,
    sdf: string,
    private readonly n: number,
    nz: number,
    flowParams: GPUBuffer,
    mask: GPUBuffer,
    maskHost: Uint32Array,
    vel: [GPUBuffer, GPUBuffer],
    scl: [GPUBuffer, GPUBuffer],
    nut: GPUBuffer,
    readonly cfg: MistConfig,
    film: { ntheta: number; acc: GPUBuffer } | null = null,
    /** "fog": this field is cfg.fog's fog section (layout in the header), not the mist bins. */
    readonly mode: "mist" | "fog" = "mist",
    /** State (ping-pong) and sink buffers of 64 n bytes shared by the mist and the fog fields. */
    shared: { bufs: [GPUBuffer, GPUBuffer]; sink: GPUBuffer } | null = null,
  ) {
    const fog = mode === "fog";
    const rd = rhoDry(cfg.inletT, cfg.inletW);
    const fogModes = fog ? (cfg.fog?.modes ?? CT_EXHAUST_MODES) : [];
    if (fogModes.length > 4) throw new Error("MistField: at most 4 CCN modes");
    const ccnN0 = (fogModes.reduce((t, m) => t + m[0], 0) * 1e6) / rd;
    if (fog) {
      this.bins = 4;
      this.d0 = [];
      this.Nin = [0, 0, 0, ccnN0];
      this.Min = [0, 0, 0, 0];
    } else {
      this.bins = Math.min(4, cfg.bins ?? 4);
      this.d0 = lognormalBins(cfg.mmd, cfg.gsd ?? 1.6, this.bins);
      const m0 = this.d0.map((d) => (THERMO.RHO_L * Math.PI * d ** 3) / 6);
      this.Min = this.d0.map(() => cfg.lwc / rd / this.bins);
      this.Nin = this.Min.map((M, k) => M / m0[k]!);
    }
    const buf = (bytes: number, label: string) => {
      const b = createStorageBuffer(device, Math.max(16, bytes), 0, label);
      this.owned.push(b);
      return b;
    };
    // With a fog field, the mist and the fog share their state and sink buffers (mist in the first 32 n
    // bytes, fog in the second): the parcel kernel reads and scavenges both through one binding each
    // (it is at the 16-storage-buffer limit).
    this.offset = shared && fog ? 32 * n : 0;
    this.buf = shared ? shared.bufs : [buf(32 * n, `${mode} A`), buf(32 * n, `${mode} B`)];
    this.flux = buf(16 * (n / nz), `${mode} outlet fluxes`);   // 4 bins per outlet column
    this.sink = shared ? shared.sink : buf(32 * n, `${mode} scavenging sinks`);
    this.wallMist = film ? film.acc : buf(4 * nz, `${mode} wall deposition`);
    const reg = (b: GPUBuffer) => (shared ? { buffer: b, offset: this.offset, size: 32 * n } : b);
    const pad4 = (v: number[]) => [0, 1, 2, 3].map((k) => v[k] ?? 0);
    const kT = defineKernel(device, transportSpec(sdf, fog));
    const mp = kT.createUniform("Mp", {
      nBins: this.bins,
      slotT: cfg.slotT,
      slotW: cfg.slotW,
      phoresis: cfg.phoresis === false ? 0 : 1,
      Nin: pad4(this.Nin),
      Min: pad4(this.Min),
      uStar: cfg.uStar,
      sctInv: 1 / (cfg.sct ?? 0.85),
      filmNtheta: film ? film.ntheta : 0,
      pad1: 0,
    });
    this.owned.push(mp);
    // transport[gas parity][mist parity]
    this.transport = [0, 1].map((g) =>
      [0, 1].map((mi) => kT.bind({ P: flowParams, Mp: mp, mask, vin: vel[g]!, scl: scl[g]!, nut, mistIn: reg(this.buf[mi]!), mistOut: reg(this.buf[1 - mi]!), flux: this.flux, wallMist: this.wallMist, sink: reg(this.sink) }, `${mode}/transport.${g}.${mi}`)),
    );
    if (fog) {
      const kF = defineKernel(device, fogExchangeSpec());
      const md = (m: number) => {
        const v = fogModes[m];
        return v ? [(v[0] * 1e6) / rd, v[1], Math.log(v[2]), v[3]] : [0, 1e-7, 0.5, 0.3];
      };
      const fp = kF.createUniform("F", {
        slotT: cfg.slotT, slotW: cfg.slotW, nModes: fogModes.length, pad0: 0,
        tauAct: cfg.fog?.tauAct ?? 1e-3, alphaC: cfg.fog?.alphaC ?? 1.0, N0: ccnN0, pad1: 0,
        m0: md(0), m1: md(1), m2: md(2), m3: md(3),
      });
      this.owned.push(fp);
      this.exchange = [0, 1].map((g) => [0, 1].map((mi) => kF.bind({ P: flowParams, F: fp, mask, scl: scl[g]!, mist: reg(this.buf[mi]!) }, `fog/exchange.${g}.${mi}`)));
    } else {
      const kE = defineKernel(device, exchangeSpec());
      this.exchange = [0, 1].map((g) => [0, 1].map((mi) => kE.bind({ P: flowParams, Mp: mp, mask, scl: scl[g]!, mist: reg(this.buf[mi]!) }, `mist/exchange.${g}.${mi}`)));
    }
    // Initial state.
    const init = new Float32Array(8 * n);
    if ((cfg.initial ?? "inlet") === "inlet") {
      for (let c = 0; c < n; c++) {
        if (!(maskHost[c]! & MASK.CENTRE)) continue;
        for (let k = 0; k < this.bins; k++) {
          init[8 * c + k] = this.Nin[k]!;
          init[8 * c + 4 + k] = this.Min[k]!;
        }
      }
    }
    device.queue.writeBuffer(this.buf[0], this.offset, init);
  }

  /** The current mist buffer (2 vec4 per cell: N bins, M bins), and its parity. */
  get current(): GPUBuffer {
    return this.buf[this.cur];
  }
  get parity(): 0 | 1 {
    return this.cur;
  }

  /** Encodes one mist step after a gas step whose current gas buffers have parity `gas`. */
  encode(pass: GPUComputePassEncoder, gas: 0 | 1): void {
    this.transport[gas]![this.cur]!.runLinear(pass, this.n);
    this.cur = (1 - this.cur) as 0 | 1;
    this.exchange[gas]![this.cur]!.runLinear(pass, this.n);
  }

  /** Cumulative outlet mist mass (kg) in total and per bin, and the wall deposition per layer. */
  async readFluxes(): Promise<{ outlet: number; outletByBin: number[]; wall: Float32Array }> {
    const [f, w] = await readBuffers(this.device, [{ buffer: this.flux, byteLength: this.flux.size }, { buffer: this.wallMist, byteLength: this.wallMist.size }]);
    const byBin = [0, 0, 0, 0];
    for (let i = 0; i < f!.length; i++) byBin[i % 4]! += f![i]!;
    return { outlet: byBin.reduce((a, b) => a + b, 0), outletByBin: byBin.slice(0, this.bins), wall: w! };
  }

  get bytes(): number {
    return this.owned.reduce((s, b) => s + b.size, 0);
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
