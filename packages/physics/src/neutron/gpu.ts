// The blanket transport on the GPU: reference.ts's algorithm in WGSL, one thread
// per history. Same geometry lookup, same delta tracking, same per-history PCG
// stream (HistoryRng), so a GPU history follows its CPU twin until f32 rounding
// parts them; agreement is then statistical, checked in test/neutron/gpu.
//
// Tallies never go through float atomics: each thread accumulates its history's
// tritium and heating per region in registers, the workgroup sums them in shared
// memory, and one row per workgroup lands in `partials`, which the host adds up in
// f64. (Summing ~1e6 contributions of ~1e-2 into one f32 would lose them below
// its ulp.)
//
// The (R, Z) map of heating and tritium production is the exception: far too
// many cells for registers, so it takes f32 compare-and-swap adds into a buffer
// cleared every dispatch (<= one dispatch's worth per cell, well inside f32), which
// the host folds into f64.
//
// Buffers: params (uniform), xs, mu, geom (read), partials, map (read_write) --
// five storage bindings, under WebGPU's default 8.
//
// Coupled n-gamma (reference.ts says how): a kernel variant, compiled only when the pack's
// photon extension is in use, so the neutron-only kernel is unchanged. Photon constants ride
// in xs after the neutron ones and their cosine tables in mu after the neutron tables; each
// photon is transported inside the neutron's collision (photonRun) on a forked stream.

import { atomicAddF32, createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import type { Neutpack } from "./neutpack.js";
import type { DamageSidecar } from "./damage.js";
import type { ActivationSidecar } from "./activation.js";
import { BlanketGeometry, RasterGeometry, REGIONS, TF_FACE_CM, TF_HALF_H_CM } from "./geometry.js";
import { ConformalGeometry, conformalSource } from "./conformal.js";
import { DEFAULT_FILL, photonsAvailable, plasmaRings, pointSourceTables, PHOTON_FORK, PHOTON_KAPPA, SPLIT_CM, SPLIT_MAX, SPLIT_STACK, type RegionFill } from "./reference.js";
import { SAFE_MARGIN, SAFE_SHRINK } from "./geometry.js";

export const NEUTRON_WORKGROUP = 64;
const NREG = REGIONS.length; // 11
// per region: tritium, heating; then fast (>0.1 MeV) track length on the inboard TF
// leg's plasma-facing face near the midplane (ARC's lifetime limit is the PEAK TF
// fluence) and in the first wall
// then per region: NRT damage energy (eV) and He atoms (damage.ts turns them into dpa, appm)
// then per region x coarse activation group: track length (activation.ts folds it with the
// sidecar's coarse cross sections); off unless an activation sidecar is given
export const ACT_GC = 8;
const ACT0 = 4 * NREG + 2;
// photon variant only: per region, the photon part of the heating (already in NREG + r)
const PH0 = ACT0 + NREG * ACT_GC;
const FAST_COIL = 2 * NREG, FAST_FW = 2 * NREG + 1, DMG0 = 2 * NREG + 2, HE0 = 3 * NREG + 2;
// the workgroup sum runs in chunks of RCH accumulators (workgroup memory stays < 16 KiB)
const RCH = 48;
// sensitivity variant: d(TBR)/d(alpha_r) and d(TF fast track)/d(alpha_r) per source neutron,
// alpha_r scaling every cross section of region r = 1..9 (its density), by the score-function
// (likelihood-ratio) method on the delta-tracking path: each history carries
// L_r = sum over its tentative collisions in r of (+1 if real, -sigma_t / (sigma_maj - sigma_t)
// if virtual), whose conditional mean is N_real,r - sigma_t * (track length in r), the
// derivative of the path's log-likelihood. A score's derivative is score * L (+ score itself
// for the tritium scored in r, whose cross section also scales). The majorant is inflated by
// MAJ_SENS so sigma_maj - sigma_t never vanishes (that term's variance would). Weights from
// implicit capture (nu sigma_s / sigma_t) and splitting / roulette do not depend on alpha.
const NSENS = 9;
const MAJ_SENS = 1.25;
const baseOf = (photon: boolean) => PH0 + (photon ? NREG : 0);
const naccOf = (sens: boolean, photon: boolean) => baseOf(photon) + (sens ? 2 * NSENS : 0);
export { TF_FACE_CM, TF_HALF_H_CM };

const FIELDS: [string, "u32" | "f32" | "i32"][] = [
  ["G", "u32"], ["nmu", "u32"], ["nCell", "u32"], ["dtGroup", "u32"],
  ["seed", "u32"], ["histOffset", "u32"], ["nHist", "u32"], ["nRings", "u32"],
  ["nr", "u32"], ["nz", "u32"], ["oWOut", "u32"], ["oTrit", "u32"],
  ["oKerma", "u32"], ["oMaj", "u32"], ["oRow", "u32"], ["oRings", "u32"],
  ["oTrG", "u32"], ["oTrCdf", "u32"], ["gFast", "u32"], ["mapOn", "u32"],
  ["mapNr", "u32"], ["mapNz", "u32"], ["splitMax", "u32"], ["mode", "u32"],
  ["mapR0", "f32"], ["mapZ0", "f32"], ["mapH", "f32"], ["padE", "f32"],
  ["r0", "f32"], ["z0", "f32"], ["h", "f32"], ["pad0", "f32"],
  ...["b", "t", "s", "c"].flatMap((p) => [[`${p}Rmin`, "f32"], [`${p}Rmax`, "f32"], [`${p}Zmin`, "f32"], [`${p}Zmax`, "f32"]] as [string, "f32"][]),
  ["e0", "f32"], ["e1", "f32"], ["e2", "f32"], ["e3", "f32"],
  ["e4", "f32"], ["pad1", "f32"], ["pad2", "f32"], ["pad3", "f32"],
  ...Array.from({ length: 12 }, (_, i) => [`cell${i}`, "i32"] as [string, "i32"]),
  // raster mode (mode 1): point source on the axis
  ["srcAx", "f32"], ["srcAy", "f32"], ["srcAz", "f32"], ["srcZ", "f32"],
  // damage / He response offsets in xs (0 responses when no sidecar)
  // fine -> coarse activation group map in xs, and whether to tally it
  ["oDmg", "u32"], ["oHe", "u32"], ["oAct", "u32"], ["actOn", "u32"],
  // conformal mode (mode 2, conformal.ts): phi planes over a half field period, the
  // outer offsets of blanket / tank / shield / coil
  ["nphi", "u32"], ["nfp", "u32"], ["dphi", "f32"], ["e5", "f32"],
  ["e6", "f32"], ["e7", "f32"], ["e8", "f32"], ["padH", "f32"],
  // tokamak ports (mode 0): nPorts equatorial ducts through first wall .. tank wall (regions 1-7) on the
  // outboard side (R > portR), toroidal half-angle portHalfAngle, |Z| < portHalfZ: void there
  ["nPorts", "u32"], ["portHalfAngle", "f32"], ["portHalfZ", "f32"], ["portR", "f32"],
  // photon variant: photon groups, cosine bins and table offsets (xs; oMuP in mu)
  ["photonOn", "u32"], ["PG", "u32"], ["nmuP", "u32"], ["oMuP", "u32"],
  ["oPY", "u32"], ["oPRow", "u32"], ["oPH", "u32"], ["oPC", "u32"],
  ["oPS", "u32"], ["oPW", "u32"], ["oPK", "u32"], ["oPMaj", "u32"],
  ["oPRowT", "u32"], ["oPTrG", "u32"], ["oPTrCdf", "u32"], ["kappaP", "f32"],
  // spectral diagnostic (opts.spectra, mode 0): group track length in the TF face, tank wall,
  // shield, coil, then an inboard radial profile (|Z| < TF_HALF_H) of nSpecR bins of specH cm
  // from specR0, all after the map in the map buffer at oSpec
  ["specOn", "u32"], ["oSpec", "u32"], ["nSpecR", "u32"], ["specH", "f32"],
  ["specR0", "f32"], ["padS0", "f32"], ["padS1", "f32"], ["padS2", "f32"],
];
const PARAMS = uniformStruct(FIELDS as never);

function transportSpec(sens: boolean, photon = false) {
  const NACC = naccOf(sens, photon);
  const SENS_TBR = baseOf(photon), SENS_TF = SENS_TBR + NSENS;
  return {
  label: (sens ? "neutron/transport-sens" : "neutron/transport") + (photon ? "-photon" : ""),
  workgroupSize: NEUTRON_WORKGROUP,
  bindings: {
    P: { uniform: PARAMS, structName: "NeutronParams" },
    xs: { storage: "array<f32>" },
    mu: { storage: "array<f32>" },
    geom: { storage: "array<u32>" },
    partials: { storage: "array<f32>", access: "read_write" },
    map: { storage: "array<atomic<u32>>", access: "read_write" },
  },
  preamble: /* wgsl */ `
const NREG: u32 = ${NREG}u;
const NACC: u32 = ${NACC}u;
const WG: u32 = ${NEUTRON_WORKGROUP}u;
const PI: f32 = 3.14159265358979;
const TF_FACE: f32 = ${TF_FACE_CM};
const TF_HALF_H: f32 = ${TF_HALF_H_CM};
var<workgroup> wsum: array<f32, ${NEUTRON_WORKGROUP * RCH}>;
${atomicAddF32("map")}
fn mapAdd(R: f32, Z: f32, heat: f32, trit: f32) {
  let i = i32(floor((R - P.mapR0) / P.mapH));
  let j = i32(floor((Z - P.mapZ0) / P.mapH));
  if (i < 0 || j < 0 || u32(i) >= P.mapNr || u32(j) >= P.mapNz) { return; }
  let k = 2u * (u32(j) * P.mapNr + u32(i));
  if (heat != 0.0) { mapAtomicAdd(k, heat); }
  if (trit != 0.0) { mapAtomicAdd(k + 1u, trit); }
}

fn pcgOut(state: u32) -> u32 {
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn pcgHash(x: u32) -> u32 { return pcgOut(x * 747796405u + 2891336453u); }
fn rnd(s: ptr<function, u32>) -> f32 {
  *s = *s * 747796405u + 2891336453u;
  return (f32(pcgOut(*s) >> 8u) + 0.5) / 16777216.0;
}

fn cellOf(r: u32) -> i32 {
  switch r {
    case 0u: { return P.cell0; } case 1u: { return P.cell1; } case 2u: { return P.cell2; }
    case 3u: { return P.cell3; } case 4u: { return P.cell4; } case 5u: { return P.cell5; }
    case 6u: { return P.cell6; } case 7u: { return P.cell7; } case 8u: { return P.cell8; }
    case 9u: { return P.cell9; } case 10u: { return P.cell10; } default: { return -1; }
  }
}

fn inBox(R: f32, Z: f32, rmin: f32, rmax: f32, zmin: f32, zmax: f32) -> bool {
  return R >= rmin && R < rmax && Z >= zmin && Z < zmax;
}

// geom is u32 so the raster's packed bytes read exactly; floats ride as bit patterns
fn gf(k: u32) -> f32 { return bitcast<f32>(geom[k]); }

// mode 1: region id from an (R, Z) byte raster about the z axis (geometry.ts RasterGeometry)
fn rasterRegion(R: f32, Z: f32) -> u32 {
  let fz = (Z - P.z0) / P.h;
  if (fz < 0.0) { return NREG; }
  let i = u32(floor(R / P.h));
  let j = u32(floor(fz));
  if (i >= P.nr || j >= P.nz) { return NREG; }
  let k = j * P.nr + i;
  let v = (geom[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu;
  return select(v, NREG, v == 255u);
}

// reference.ts aroundAxis
fn aroundAxis(a: vec3f, mu: f32, phi: f32) -> vec3f {
  var b = vec3f(0.0);
  let aa = abs(a);
  if (aa.x <= aa.y && aa.x <= aa.z) { b.x = 1.0; } else if (aa.y <= aa.z) { b.y = 1.0; } else { b.z = 1.0; }
  let e1 = normalize(b - dot(b, a) * a);
  let e2 = cross(a, e1);
  let st = sqrt(max(0.0, 1.0 - mu * mu));
  return mu * a + st * (cos(phi) * e1 + sin(phi) * e2);
}

fn sdf(R: f32, Z: f32) -> f32 {
  let fx = (R - P.r0) / P.h;
  let fz = (Z - P.z0) / P.h;
  let i = u32(clamp(floor(fx), 0.0, f32(P.nr - 2u)));
  let j = u32(clamp(floor(fz), 0.0, f32(P.nz - 2u)));
  let tx = fx - f32(i);
  let tz = fz - f32(j);
  let n = P.nr;
  let a = gf(j * n + i) + (gf(j * n + i + 1u) - gf(j * n + i)) * tx;
  let b = gf((j + 1u) * n + i) + (gf((j + 1u) * n + i + 1u) - gf((j + 1u) * n + i)) * tx;
  return a + (b - a) * tz;
}

// region id as in geometry.ts; NREG means "left for good"
fn region(R: f32, Z: f32) -> u32 {
  if (P.mode == 1u) { return rasterRegion(R, Z); }
  if (R >= P.cRmax || Z < P.cZmin || Z >= P.cZmax) { return NREG; }
  if (R < P.cRmin) { return 10u; }
  if (!inBox(R, Z, P.sRmin, P.sRmax, P.sZmin, P.sZmax)) { return 9u; }
  if (!inBox(R, Z, P.tRmin, P.tRmax, P.tZmin, P.tZmax)) { return 8u; }
  if (!inBox(R, Z, P.bRmin, P.bRmax, P.bZmin, P.bZmax)) { return 7u; }
  let d = sdf(R, Z);
  if (d < 0.0) { return 0u; }
  if (d < P.e0) { return 1u; }
  if (d < P.e1) { return 2u; }
  if (d < P.e2) { return 3u; }
  if (d < P.e3) { return 4u; }
  if (d < P.e4) { return 5u; }
  return 6u;
}

// mode 2 (conformal.ts): signed distance to a 3-D first wall on (R, Z, phi) planes over
// one half field period; the rest of the torus by symmetry
fn sdf3(x: vec3f) -> f32 {
  let R = length(x.xy);
  let per = 2.0 * PI / f32(P.nfp);
  var ph = atan2(x.y, x.x);
  ph = ph - floor(ph / per) * per;
  var Z = x.z;
  if (ph > 0.5 * per) { ph = per - ph; Z = -Z; }
  let fx = (R - P.r0) / P.h;
  let fz = (Z - P.z0) / P.h;
  let i = u32(clamp(floor(fx), 0.0, f32(P.nr - 2u)));
  let j = u32(clamp(floor(fz), 0.0, f32(P.nz - 2u)));
  let tx = fx - f32(i);
  let tz = fz - f32(j);
  let n = P.nr;
  let pl = P.nr * P.nz;
  var k = 0u;
  var tp = 0.0;
  if (P.nphi > 1u) {
    let fp = ph / P.dphi;
    k = u32(clamp(floor(fp), 0.0, f32(P.nphi - 2u)));
    tp = fp - f32(k);
  }
  var v = array<f32, 2>(0.0, 0.0);
  for (var q = 0u; q < min(P.nphi, 2u); q++) {
    let o = (k + q) * pl;
    let a = gf(o + j * n + i) + (gf(o + j * n + i + 1u) - gf(o + j * n + i)) * tx;
    let b = gf(o + (j + 1u) * n + i) + (gf(o + (j + 1u) * n + i + 1u) - gf(o + (j + 1u) * n + i)) * tx;
    v[q] = a + (b - a) * tz;
  }
  return v[0] + (v[1] - v[0]) * tp;
}

var<private> lastD: f32 = 0.0;
// conformal.ts ConformalGeometry.region; 10 = void inside the bounding cylinder
fn region3(x: vec3f) -> u32 {
  let R = length(x.xy);
  if (R >= P.cRmax || abs(x.z) >= P.cZmax) { return NREG; }
  if (R < P.r0) { return 10u; }
  let d = sdf3(x);
  lastD = d;
  if (d < 0.0) { return 0u; }
  if (d < P.e0) { return 1u; }
  if (d < P.e1) { return 2u; }
  if (d < P.e2) { return 3u; }
  if (d < P.e3) { return 4u; }
  if (d < P.e4) { return 5u; }
  if (d < P.e5) { return 6u; }
  if (d < P.e6) { return 7u; }
  if (d < P.e7) { return 8u; }
  if (d < P.e8) { return 9u; }
  return 10u;
}

const SPLIT_CM: f32 = ${SPLIT_CM}.0;
const SPLIT_STACK: u32 = ${SPLIT_STACK}u;
// reference.ts splitLevel; mode 2 splits by depth beyond the blanket, everywhere
fn splitLevel(x: vec3f) -> u32 {
  if (P.mode == 2u) {
    let R = length(x.xy);
    if (R >= P.cRmax || abs(x.z) >= P.cZmax || R < P.r0) { return 0u; }
    return min(P.splitMax, u32(floor(max(0.0, sdf3(x) - P.e5) / SPLIT_CM)));
  }
  let R = length(x.xy);
  let Z = x.z;
  if (R >= P.tRmin || Z < P.tZmin || Z >= P.tZmax) { return 0u; }
  return min(P.splitMax, u32(floor((P.tRmin - R) / SPLIT_CM)));
}

fn rotate(u: vec3f, mu: f32, phi: f32) -> vec3f {
  let sinT = sqrt(max(0.0, 1.0 - mu * mu));
  let cp = cos(phi);
  let sp = sin(phi);
  let a = sqrt(max(0.0, 1.0 - u.z * u.z));
  if (a > 1e-6) {
    return vec3f(
      mu * u.x + sinT * (u.x * u.z * cp - u.y * sp) / a,
      mu * u.y + sinT * (u.y * u.z * cp + u.x * sp) / a,
      mu * u.z - sinT * a * cp);
  }
  return vec3f(sinT * cp, sinT * sp, select(-1.0, 1.0, u.z >= 0.0) * mu);
}
${photon ? PHOTON_WGSL(NACC) : ""}`,
  body: /* wgsl */ `
var acc: array<f32, ${NACC}>;
for (var k = 0u; k < NACC; k++) { acc[k] = 0.0; }
${sens ? "var Ls: array<f32, 9>;\nfor (var k = 0u; k < 9u; k++) { Ls[k] = 0.0; }\nvar stL: array<array<f32, 9>, SPLIT_STACK>;" : ""}
let G = P.G;
if (index < P.nHist) {
  var s = pcgHash(pcgHash(P.seed) ^ (P.histOffset + index));
  var x: vec3f;
  var u: vec3f;
  var g: u32;
  let u0 = rnd(&s);
  let ro = P.oRings;
  let nR = P.nRings;
  if (P.mode == 1u) {
    // point source (reference.ts): bin by strength, cosine uniform in it, group by its spectrum
    // tables at ro: binCdf[nR] | muLo[nR] | muHi[nR] | groupCdf[nR * G]
    var b = 0u;
    loop { if (b >= nR - 1u || gf(ro + b) >= u0) { break; } b++; }
    let mu = gf(ro + nR + b) + (gf(ro + 2u * nR + b) - gf(ro + nR + b)) * rnd(&s);
    u = aroundAxis(vec3f(P.srcAx, P.srcAy, P.srcAz), mu, 2.0 * PI * rnd(&s));
    x = vec3f(0.0, 0.0, P.srcZ);
    let ug = rnd(&s);
    let gc = ro + 3u * nR + b * P.G;
    g = 0u;
    loop { if (g >= P.G - 1u || gf(gc + g) >= ug) { break; } g++; }
  } else {
    // ---- source ring by bisection on its CDF
    var lo = 0u;
    var hi = nR - 1u;
    loop {
      if (lo >= hi) { break; }
      let m = (lo + hi) >> 1u;
      if (gf(ro + select(2u, 3u, P.mode == 2u) * nR + m) < u0) { lo = m + 1u; } else { hi = m; }
    }
    if (P.mode == 2u) {
      // a point of the half-period table (x | y | z | cdf), then a random field period
      // and stellarator flip ((phi, Z) -> (-phi, -Z))
      var q = vec3f(gf(ro + lo), gf(ro + nR + lo), gf(ro + 2u * nR + lo));
      if (rnd(&s) < 0.5) { q = vec3f(q.x, -q.y, -q.z); }
      let pr = 2.0 * PI * floor(rnd(&s) * f32(P.nfp)) / f32(P.nfp);
      x = vec3f(q.x * cos(pr) - q.y * sin(pr), q.x * sin(pr) + q.y * cos(pr), q.z);
    } else {
      let phi0 = 2.0 * PI * rnd(&s);
      x = vec3f(gf(ro + lo) * cos(phi0), gf(ro + lo) * sin(phi0), gf(ro + nR + lo));
    }
    let mu0 = 2.0 * rnd(&s) - 1.0;
    let ph = 2.0 * PI * rnd(&s);
    let st = sqrt(max(0.0, 1.0 - mu0 * mu0));
    u = vec3f(st * cos(ph), st * sin(ph), mu0);
    g = P.dtGroup;
  }
  var w = 1.0;
  var lvl = 0u;
  var sp = 0u;
  var stP: array<vec4f, SPLIT_STACK>;
  var stD: array<vec4f, SPLIT_STACK>;
  var stS: array<vec2u, SPLIT_STACK>;
  loop {
  for (var step = 0u; step < 400000u; step++) {
    // geometric splitting / roulette at the start of a step (reference.ts says why)
    let L = splitLevel(x);
    if (L > lvl) {
      let n = 1u << (L - lvl);
      if (sp + n - 1u <= SPLIT_STACK) {
        w = w / f32(n);
        for (var k = 1u; k < n; k++) {
          stP[sp] = vec4f(x, w);
          stD[sp] = vec4f(u, bitcast<f32>(g));
          stS[sp] = vec2u(pcgHash(s ^ (k * 0x9e3779b9u)), L);
          ${sens ? "stL[sp] = Ls;" : ""}
          sp++;
        }
      }
      lvl = L;
    } else if (L < lvl) {
      let pk = 1.0 / f32(1u << (lvl - L));
      if (rnd(&s) < pk) { w = w / pk; lvl = L; } else { break; }
    }
    let sm = xs[P.oMaj + g]${sens ? ` * ${MAJ_SENS}` : ""};
    x += (-log(rnd(&s)) / sm) * u;
    let Rx = length(x.xy);
    var reg: u32;
    if (P.mode == 2u) { reg = region3(x); } else { reg = region(Rx, x.z); }
    if (P.nPorts > 0u && reg >= 1u && reg <= 7u && Rx > P.portR && abs(x.z) < P.portHalfZ) {
      let per = 2.0 * PI / f32(P.nPorts);
      var a = atan2(x.y, x.x);
      a = a - floor(a / per) * per;
      if (min(a, per - a) < P.portHalfAngle) { reg = 10u; }
    }
    if (reg >= NREG) { break; }
    let c = cellOf(reg);
    if (c < 0) { continue; }
    let cg = u32(c) * G + g;
    let f = w / sm;
    let ft = f * xs[P.oTrit + cg];
    let fh = f * xs[P.oKerma + cg];
    acc[reg] += ft;
    acc[NREG + reg] += fh;
    ${sens ? `if (P.mode != 1u && (reg == 3u || reg == 6u)) {
      for (var q = 0u; q < 9u; q++) { acc[${SENS_TBR}u + q] += ft * Ls[q]; }
      acc[${SENS_TBR}u + reg - 1u] += ft;
    }` : ""}
    acc[${DMG0}u + reg] += f * xs[P.oDmg + cg];
    acc[${HE0}u + reg] += f * xs[P.oHe + cg];
    if (P.actOn == 1u) { acc[${ACT0}u + reg * ${ACT_GC}u + u32(xs[P.oAct + g])] += f; }
    if (P.mode != 1u && g < P.gFast) {
      // TF face: tokamak, the inboard leg's plasma side near the midplane; conformal, the
      // coil layer's plasma-facing TF_FACE everywhere
      if (P.mode == 0u && reg == 9u && Rx >= P.sRmin - TF_FACE && Rx < P.sRmin && abs(x.z) < TF_HALF_H) { acc[${FAST_COIL}u] += f; }
      if (P.mode == 2u && reg == 9u && lastD < P.e7 + TF_FACE) { acc[${FAST_COIL}u] += f; }
      ${sens ? `if (reg == 9u && ((P.mode == 0u && Rx >= P.sRmin - TF_FACE && Rx < P.sRmin && abs(x.z) < TF_HALF_H) || (P.mode == 2u && lastD < P.e7 + TF_FACE))) {
        for (var q = 0u; q < 9u; q++) { acc[${SENS_TF}u + q] += f * Ls[q]; }
      }` : ""}
      if (reg == 1u) { acc[${FAST_FW}u] += f; }
    }
    if (P.mapOn == 1u && reg >= 1u && reg <= 6u) { mapAdd(Rx, x.z, fh, ft); }
    if (P.specOn == 1u && P.mode == 0u && reg >= 7u && reg <= 9u) {
      if (reg == 9u && Rx >= P.sRmin - TF_FACE && Rx < P.sRmin && abs(x.z) < TF_HALF_H) { mapAtomicAdd(P.oSpec + g, f); }
      mapAtomicAdd(P.oSpec + (reg - 6u) * G + g, f);
      let ib = i32(floor((Rx - P.specR0) / P.specH));
      if (abs(x.z) < TF_HALF_H && ib >= 0 && u32(ib) < P.nSpecR) { mapAtomicAdd(P.oSpec + (4u + u32(ib)) * G + g, f); }
    }
    if (rnd(&s) * sm >= xs[cg]) {
      ${sens ? "if (reg >= 1u && reg <= 9u) { Ls[reg - 1u] -= xs[cg] / (sm - xs[cg]); }" : ""}
      continue;
    }
    ${sens ? "if (reg >= 1u && reg <= 9u) { Ls[reg - 1u] += 1.0; }" : ""}
    ${photon ? `// one photon at the expected yield, transported now on a forked stream (s untouched)
    {
      let wp0 = w * xs[P.oPY + cg];
      if (wp0 > 0.0) { photonRun(x, reg, u32(c), g, wp0, pcgHash(s ^ ${PHOTON_FORK}u), &acc); }
    }` : ""}
    // real collision: implicit capture with multiplicity
    w *= xs[P.oWOut + cg];
    // roulette; in the tank wall, shield and coil the floor drops 250x so the few
    // neutrons that get that deep keep scoring on the TF face (unbiased either way)
    let wr = select(0.25, 0.001, P.mode != 1u && reg >= 7u && reg <= 9u);
    if (w < wr) {
      if (rnd(&s) * wr < w) { w = wr; } else { break; }
    }
    // outgoing group: scan this group's sparse transfer row (global entry indices)
    let ug = rnd(&s);
    var e = u32(xs[P.oRow + u32(c) * (G + 1u) + g]);
    let end = u32(xs[P.oRow + u32(c) * (G + 1u) + g + 1u]) - 1u;
    loop {
      if (e >= end || xs[P.oTrCdf + e] >= ug) { break; }
      e++;
    }
    let h2 = u32(xs[P.oTrG + e]);
    // cosine: histogram bin by bisection, uniform inside
    let base = e * (P.nmu + 1u);
    let um = rnd(&s);
    var a = 0u;
    var b = P.nmu;
    loop {
      if (b - a <= 1u) { break; }
      let m = (a + b) >> 1u;
      if (mu[base + m] <= um) { a = m; } else { b = m; }
    }
    let mucos = -1.0 + (f32(a) + rnd(&s)) * 2.0 / f32(P.nmu);
    u = normalize(rotate(u, mucos, 2.0 * PI * rnd(&s)));
    g = h2;
  }
  if (sp == 0u) { break; }
  sp--;
  x = stP[sp].xyz; w = stP[sp].w;
  u = stD[sp].xyz; g = bitcast<u32>(stD[sp].w);
  s = stS[sp].x; lvl = stS[sp].y;
  ${sens ? "Ls = stL[sp];" : ""}
  }
}
// ---- workgroup sum, one row per workgroup, ${RCH} accumulators at a time
let wgId = wid.x + wid.y * nwg.x;
for (var c0 = 0u; c0 < NACC; c0 += ${RCH}u) {
  for (var k = 0u; k < ${RCH}u; k++) { if (c0 + k < NACC) { wsum[li * ${RCH}u + k] = acc[c0 + k]; } }
  workgroupBarrier();
  if (li < ${RCH}u && c0 + li < NACC) {
    var t = 0.0;
    for (var q = 0u; q < WG; q++) { t += wsum[q * ${RCH}u + li]; }
    partials[wgId * NACC + c0 + li] = t;
  }
  workgroupBarrier();
}
`,
} as const;
}

/** The photon variant's WGSL: geometry helpers and photonRun (reference.ts photonHistory). */
function PHOTON_WGSL(NACC: number): string {
  return /* wgsl */ `
const PH0: u32 = ${PH0}u;
const SAFE_SHRINK: f32 = ${SAFE_SHRINK};
const SAFE_MARGIN: f32 = ${SAFE_MARGIN};

// region at x, ports included (the neutron loop's lookup, as a function)
fn regionAt(x: vec3f) -> u32 {
  let Rx = length(x.xy);
  var reg: u32;
  if (P.mode == 2u) { reg = region3(x); } else { reg = region(Rx, x.z); }
  if (P.nPorts > 0u && reg >= 1u && reg <= 7u && Rx > P.portR && abs(x.z) < P.portHalfZ) {
    let per = 2.0 * PI / f32(P.nPorts);
    var a = atan2(x.y, x.x);
    a = a - floor(a / per) * per;
    if (min(a, per - a) < P.portHalfAngle) { reg = 10u; }
  }
  return reg;
}

fn edgeK(k: u32) -> f32 {
  switch k {
    case 0u: { return P.e0; } case 1u: { return P.e1; } case 2u: { return P.e2; }
    case 3u: { return P.e3; } case 4u: { return P.e4; } case 5u: { return P.e5; }
    case 6u: { return P.e6; } case 7u: { return P.e7; } case 8u: { return P.e8; }
    default: { return 0.0; }
  }
}

// geometry.ts layerGap: distance from first-wall offset d to the edges of layer reg
fn layerGap(d: f32, reg: u32, ne: u32) -> f32 {
  if (reg == 0u) { return -d; }
  var lo = 0.0;
  if (reg >= 2u) { lo = edgeK(reg - 2u); }
  if (reg - 1u < ne) { return min(d - lo, edgeK(reg - 1u) - d); }
  return d - lo;
}

fn boxIn(R: f32, Z: f32, rmin: f32, rmax: f32, zmin: f32, zmax: f32) -> f32 {
  return min(min(R - rmin, rmax - R), min(Z - zmin, zmax - Z));
}
fn boxOut(R: f32, Z: f32, rmin: f32, rmax: f32, zmin: f32, zmax: f32) -> f32 {
  let dx = max(max(rmin - R, R - rmax), 0.0);
  let dz = max(max(zmin - Z, Z - zmax), 0.0);
  return sqrt(dx * dx + dz * dz);
}

// lower bound on the distance to the port voids' boundary: inside, the nearest constraint;
// outside, the largest violated one (port = R > portR, |Z| < portHalfZ, within the wedge)
fn portDist(x: vec3f) -> f32 {
  let R = length(x.xy);
  let per = 2.0 * PI / f32(P.nPorts);
  var a = atan2(x.y, x.x);
  a = a - floor(a / per) * per;
  let da = P.portHalfAngle - min(a, per - a);
  let c1 = R - P.portR;
  let c2 = P.portHalfZ - abs(x.z);
  let c3 = sign(da) * R * sin(min(abs(da), 0.5 * PI));
  if (c1 > 0.0 && c2 > 0.0 && c3 > 0.0) { return min(c1, min(c2, c3)); }
  return max(max(-c1, -c2), -c3);
}

// geometry.ts BlanketGeometry.safeDistance (mode 0), its conformal analogue (mode 2); none for rasters
fn safeDist(x: vec3f, reg: u32) -> f32 {
  let R = length(x.xy);
  let Z = x.z;
  var r = 0.0;
  if (P.mode == 1u) { return 0.0; }
  if (P.mode == 0u) {
    if (reg == 10u) {
      if (R < P.cRmin) { r = min(P.cRmin - R, min(Z - P.cZmin, P.cZmax - Z)); }
      else { r = boxIn(R, Z, P.tRmin, P.tRmax, P.tZmin, P.tZmax); } // a port void
    } else if (reg == 9u) { r = min(boxIn(R, Z, P.cRmin, P.cRmax, P.cZmin, P.cZmax), boxOut(R, Z, P.sRmin, P.sRmax, P.sZmin, P.sZmax)); }
    else if (reg == 8u) { r = min(boxIn(R, Z, P.sRmin, P.sRmax, P.sZmin, P.sZmax), boxOut(R, Z, P.tRmin, P.tRmax, P.tZmin, P.tZmax)); }
    else if (reg == 7u) { r = min(boxIn(R, Z, P.tRmin, P.tRmax, P.tZmin, P.tZmax), boxOut(R, Z, P.bRmin, P.bRmax, P.bZmin, P.bZmax)); }
    else { r = min(boxIn(R, Z, P.bRmin, P.bRmax, P.bZmin, P.bZmax), layerGap(sdf(R, Z), reg, 5u)); }
    if (P.nPorts > 0u && R > P.portR - r) { r = min(r, portDist(x)); }
  } else {
    r = min(P.cRmax - R, P.cZmax - abs(Z));
    r = min(r, abs(R - P.r0));
    if (R >= P.r0) { r = min(r, layerGap(sdf3(x), reg, 9u)); }
  }
  return max(0.0, r * SAFE_SHRINK - SAFE_MARGIN);
}

// one photon born at x (region reg0, cell c0) from a neutron in group g, weight wp0
fn photonRun(x0: vec3f, reg0: u32, c0: u32, g: u32, wp0: f32, seed: u32, acc: ptr<function, array<f32, ${NACC}>>) {
  var s = seed;
  var wp = wp0;
  var wr = select(0.25, 0.001, reg0 >= 7u && reg0 <= 9u);
  if (wp < wr) { if (rnd(&s) * wr < wp) { wp = wr; } else { return; } }
  let G = P.G;
  let PGn = P.PG;
  let ug = rnd(&s);
  var e = u32(xs[P.oPRow + c0 * (G + 1u) + g]);
  let pend = u32(xs[P.oPRow + c0 * (G + 1u) + g + 1u]) - 1u;
  loop { if (e >= pend || xs[P.oPC + e] >= ug) { break; } e++; }
  var h = u32(xs[P.oPH + e]);
  let mu0 = 2.0 * rnd(&s) - 1.0;
  let ph0 = 2.0 * PI * rnd(&s);
  let st0 = sqrt(max(0.0, 1.0 - mu0 * mu0));
  var u = vec3f(st0 * cos(ph0), st0 * sin(ph0), mu0);
  var x = x0;
  var reg = reg0;
  for (var step = 0u; step < 400000u; step++) {
    let smaj = xs[P.oPMaj + h];
    if (!(smaj > 0.0)) { return; }
    let cc = cellOf(reg);
    let rho = safeDist(x, reg);
    var sm = smaj;
    var lim = 3.0e38;
    if (rho * smaj > P.kappaP) {
      lim = rho;
      sm = 0.0;
      if (cc >= 0) { sm = xs[P.oPS + u32(cc) * PGn + h]; }
    }
    var dist = lim;
    if (sm > 0.0) { dist = -log(rnd(&s)) / sm; }
    if (dist >= lim) {
      x += lim * u;
      reg = regionAt(x);
      if (reg >= NREG) { return; }
      continue;
    }
    x += dist * u;
    reg = regionAt(x);
    if (reg >= NREG) { return; }
    let q = cellOf(reg);
    if (q < 0) { continue; }
    let ch = u32(q) * PGn + h;
    let fh = (wp / sm) * xs[P.oPK + ch];
    (*acc)[NREG + reg] += fh;
    (*acc)[PH0 + reg] += fh;
    if (P.mapOn == 1u && reg >= 1u && reg <= 6u) { mapAdd(length(x.xy), x.z, fh, 0.0); }
    if (rnd(&s) * sm >= xs[P.oPS + ch]) { continue; }
    wp *= xs[P.oPW + ch];
    wr = select(0.25, 0.001, reg >= 7u && reg <= 9u);
    if (wp < wr) { if (rnd(&s) * wr < wp) { wp = wr; } else { return; } }
    let ut = rnd(&s);
    var k = u32(xs[P.oPRowT + u32(q) * (PGn + 1u) + h]);
    let kend = u32(xs[P.oPRowT + u32(q) * (PGn + 1u) + h + 1u]) - 1u;
    loop { if (k >= kend || xs[P.oPTrCdf + k] >= ut) { break; } k++; }
    let base = P.oMuP + k * (P.nmuP + 1u);
    let um = rnd(&s);
    var a = 0u;
    var b = P.nmuP;
    loop {
      if (b - a <= 1u) { break; }
      let m = (a + b) >> 1u;
      if (mu[base + m] <= um) { a = m; } else { b = m; }
    }
    let mucos = -1.0 + (f32(a) + rnd(&s)) * 2.0 / f32(P.nmuP);
    u = normalize(rotate(u, mucos, 2.0 * PI * rnd(&s)));
    h = u32(xs[P.oPTrG + k]);
  }
}
`;
}

export interface GpuTallies {
  histories: number;
  /** Per region (REGIONS order), per source neutron. */
  tritium: Float64Array;
  heatingEV: Float64Array;
  /** Track length above 0.1 MeV per source neutron, cm, in the inboard coil leg and the
   * first wall (divide by the volume for flux). */
  fastTrackCoil: number;
  fastTrackFw: number;
  batchTBR: number[];
  /** Per region: NRT damage energy (eV) and He atoms per source neutron (zero without a
   * damage sidecar); damage.ts damageFromRates converts them. */
  dmgEV: Float64Array;
  heAtoms: Float64Array;
  /** Per region x coarse activation group (activation sidecar's Gc): track length per source
   * neutron, cm, [r * Gc + c]; empty without an activation sidecar. activation.ts
   * computeActivation takes it as is. */
  actTrack: Float64Array;
  /** Per-dispatch TF-face track length, for its standard error. */
  batchTF: number[];
  /** Sensitivity runs only (GpuTransport opts.sensitivity): per region r = 1..9 (REGIONS[r]),
   * d(TBR)/d(alpha_r) and d(TF-face fast track length)/d(alpha_r) per source neutron, alpha_r
   * scaling all of region r's cross sections (its density). Null otherwise. */
  sensTBR: Float64Array | null;
  sensTF: Float64Array | null;
  /** (R, Z) map over the VV + blanket, per source neutron: [2 * (j * nr + i)] = heating
   * eV, [+1] = tritium atoms; cell volume 2 pi R h^2. Null when the map is off. */
  map: Float64Array | null;
  /** Whether photons were transported (coupled n-gamma heating); else heating is the local
   * KERMA x the pack's photon_factor. */
  photons: boolean;
  /** Per region, the photon part of heatingEV, eV per source neutron (zeros without photons). */
  photonHeatingEV: Float64Array;
  /** opts.spectra only: group track length per source neutron, cm, [row * G + g] (group 0 the
   * highest), rows: TF face, tank wall, shield, coil, then the inboard profile bins. */
  spectra?: Float64Array | null;
}

/** Spectral diagnostic: inboard profile bins of h cm from R = r0, n of them, |Z| < TF_HALF_H_CM. */
export interface SpectraSpec { r0: number; h: number; n: number }

/** Equatorial ports through the tokamak's vessel, tank and tank wall (outboard only),
 * centred on phi = 0, 2 pi / n, ...: toroidal width at the outboard first wall and height. */
export interface PortSpec { n: number; width_cm: number; height_cm: number }

function portParams(ports: PortSpec | null | undefined, g: BlanketGeometry | null) {
  if (!ports || !g || ports.n <= 0 || ports.width_cm <= 0 || ports.height_cm <= 0) return { nPorts: 0, portHalfAngle: 0, portHalfZ: 0, portR: 0 };
  const rOut = g.p.R0 + g.p.a;
  return { nPorts: ports.n, portHalfAngle: Math.min(Math.PI / ports.n, ports.width_cm / 2 / rOut), portHalfZ: ports.height_cm / 2, portR: g.p.R0 };
}

export interface MapGrid { r0: number; z0: number; h: number; nr: number; nz: number }

/** Packs a Neutpack + geometry onto the device; `run` transports N histories. */
export class GpuTransport {
  private readonly owned: GPUBuffer[] = [];
  private readonly kernel;
  private readonly params: GPUBuffer;
  private readonly bound: BoundSpecKernel;
  private readonly partials: GPUBuffer;
  private readonly base: Record<string, number>;
  private readonly mapBuf: GPUBuffer;
  /** The (R, Z) tally grid: the blanket box at `mapCm` resolution. */
  readonly grid: MapGrid;

  /** Region indices whose tritium counts as breeding (TBR). */
  private readonly breed: number[];
  private readonly raster: boolean;
  /** No (R, Z) map: the LIBRA rasters and conformal (3-D) geometries. */
  private readonly noMap: boolean;
  private readonly sens: boolean;
  private readonly nacc: number;
  /** Coarse activation groups tallied (0 = off). */
  private readonly actGc: number = 0;
  /** Coupled n-gamma: the pack's photon extension is in use. */
  readonly photons: boolean;
  /** Spectral diagnostic accumulators after the map (0 = off). */
  private readonly specLen: number;

  /** `geom` is the analytic axisymmetric geometry (geometry.ts), a conformal 3-D build (conformal.ts: no
   * map; the TF tally covers the whole coil face) or, for the LIBRA experiments, a
   * RasterGeometry (point source, no map / splitting / TF tally); with a raster,
   * `breeders` names its breeding regions. */
  constructor(
    private readonly device: GPUDevice, pack: Neutpack, geom: BlanketGeometry | RasterGeometry | ConformalGeometry,
    fill: RegionFill = DEFAULT_FILL, private readonly batch = 1 << 16, mapCm = 2, breeders?: string[],
    damage?: DamageSidecar | null,
    opts: {
      sensitivity?: boolean; ports?: PortSpec | null; activation?: ActivationSidecar | null;
      /** Coupled n-gamma: default on when every cell in use has photon data. */
      photons?: boolean;
      /** Safe-step threshold in global mean free paths (tests: 1e30 = global majorant only). */
      photonKappa?: number;
      /** Group spectra in the TF face, tank wall, shield, coil and an inboard profile (mode 0). */
      spectra?: SpectraSpec | null;
    } = {},
  ) {
    const G = pack.G, nmu = pack.nmu;
    this.sens = !!opts.sensitivity;
    const raster = geom instanceof RasterGeometry ? geom : null;
    const conf = geom instanceof ConformalGeometry ? geom : null;
    this.raster = !!raster;
    this.noMap = !!raster || !!conf;
    const names = raster ? raster.regionNames : [...new Set(Object.values(fill))] as string[];
    const cells = names.map((n) => {
      const c = pack.cells.get(n);
      if (!c) throw new Error(`neutpack has no cell "${n}"`);
      return c;
    });
    const nCell = cells.length;
    // coupled photons whenever every cell in use carries photon data (rasters: never)
    this.photons = (opts.photons ?? true) && !raster && photonsAvailable(pack, cells);
    if (opts.photons && !this.photons) throw new Error("photon transport needs a pack whose cells all carry photon data, on an analytic or conformal geometry");
    this.nacc = naccOf(this.sens, this.photons);
    const NACC = this.nacc;
    // xs: sigT | wOut | trit | kerma | maj | rowPtr (per cell, G+1, global entry
    // indices) | trG | trCdf. Integers ride as exact floats (all < 2^24).
    const oWOut = nCell * G, oTrit = 2 * nCell * G, oKerma = 3 * nCell * G, oMaj = 4 * nCell * G;
    const oRow = oMaj + G;
    const nnz = cells.reduce((a, c) => a + c.trG.length, 0);
    const oTrG = oRow + nCell * (G + 1), oTrCdf = oTrG + nnz;
    if (oTrCdf + nnz > 1 << 24) throw new Error("neutpack too large for float-coded indices");
    const oDmg = oTrCdf + nnz, oHe = oDmg + nCell * G, oAct = oHe + nCell * G;
    // photon tables after the neutron ones: yield per real collision | production rows (per
    // cell, G+1, global entry indices) | production photon group | cdf | photon sigT | wOut |
    // kerma | majorant | transfer rows (per cell, PG+1) | trG | trCdf
    const PG = this.photons ? pack.photon!.P : 0, nmuP = this.photons ? pack.photon!.nmu : 0;
    const pc = this.photons ? cells.map((c) => c.photon!) : [];
    const nnzProd = pc.reduce((a, c) => a + c.prodH.length, 0), nnzP = pc.reduce((a, c) => a + c.trG.length, 0);
    const oPY = oAct + G, oPRow = oPY + nCell * G, oPH = oPRow + nCell * (G + 1), oPC = oPH + nnzProd;
    const oPS = oPC + nnzProd, oPW = oPS + nCell * PG, oPK = oPW + nCell * PG, oPMaj = oPK + nCell * PG;
    const oPRowT = oPMaj + PG, oPTrG = oPRowT + nCell * (PG + 1), oPTrCdf = oPTrG + nnzP;
    const xsLen = this.photons ? oPTrCdf + nnzP : oAct + G;
    if (xsLen > 1 << 24) throw new Error("neutpack too large for float-coded indices");
    const xs = new Float32Array(xsLen);
    if (opts.activation) {
      if (opts.activation!.G !== G) throw new Error(`activation sidecar has ${opts.activation!.G} groups, pack ${G}`);
      if (opts.activation!.Gc > ACT_GC) throw new Error(`activation sidecar has ${opts.activation!.Gc} coarse groups; the kernel tallies ${ACT_GC}`);
      for (let g = 0; g < G; g++) xs[oAct + g] = opts.activation!.coarseOf[g]!;
      this.actGc = opts.activation!.Gc;
    }
    const oMuP = nnz * (nmu + 1);
    const muArr = new Float32Array(oMuP + nnzP * (nmuP + 1));
    let base = 0;
    cells.forEach((c, i) => {
      for (let g = 0; g < G; g++) {
        xs[i * G + g] = c.sigmaT[g];
        xs[oWOut + i * G + g] = c.sigmaT[g] > 0 ? c.nuScatterOut[g] / c.sigmaT[g] : 0;
        xs[oTrit + i * G + g] = c.sigmaTritium[g];
        // with photons transported the neutron deposits its photon-free KERMA
        xs[oKerma + i * G + g] = this.photons ? c.photon!.kermaN[g]! : c.kerma[g] * c.photonFactor;
        xs[oMaj + g] = Math.max(xs[oMaj + g], c.sigmaT[g]);
      }
      const dc = damage?.cells.get(names[i]!);
      if (dc) {
        if (dc.sigDamage.length !== G) throw new Error(`damage sidecar for "${names[i]}" has ${dc.sigDamage.length} groups, pack ${G}`);
        xs.set(dc.sigDamage, oDmg + i * G); xs.set(dc.sigHe, oHe + i * G);
      }
      for (let g = 0; g <= G; g++) xs[oRow + i * (G + 1) + g] = base + c.rowPtr[g];
      xs.set(c.trG, oTrG + base);
      xs.set(c.trCdf, oTrCdf + base);
      muArr.set(c.muCdf, base * (nmu + 1));
      base += c.trG.length;
    });
    let pb = 0, tb = 0;
    pc.forEach((c, i) => {
      for (let g = 0; g < G; g++) {
        const st = cells[i]!.sigmaT[g]!;
        xs[oPY + i * G + g] = st > 0 ? c.prodYield[g]! / st : 0;
      }
      for (let g = 0; g <= G; g++) xs[oPRow + i * (G + 1) + g] = pb + c.prodRowPtr[g]!;
      xs.set(c.prodH, oPH + pb); xs.set(c.prodCdf, oPC + pb);
      pb += c.prodH.length;
      for (let h = 0; h < PG; h++) {
        xs[oPS + i * PG + h] = c.sigmaT[h]!;
        xs[oPW + i * PG + h] = c.sigmaT[h]! > 0 ? c.nuOut[h]! / c.sigmaT[h]! : 0;
        xs[oPK + i * PG + h] = c.kerma[h]!;
        xs[oPMaj + h] = Math.max(xs[oPMaj + h]!, c.sigmaT[h]!);
      }
      for (let h = 0; h <= PG; h++) xs[oPRowT + i * (PG + 1) + h] = tb + c.rowPtr[h]!;
      xs.set(c.trG, oPTrG + tb); xs.set(c.trCdf, oPTrCdf + tb);
      muArr.set(c.muCdf, oMuP + tb * (nmuP + 1));
      tb += c.trG.length;
    });
    // geom (u32): analytic = SDF floats | rings R | Z | cdf; raster = packed bytes | point-source tables
    let geomArr: Uint32Array, oRings: number, nR: number;
    if (raster) {
      const nb = Math.ceil(raster.ids.length / 4);
      const t = pointSourceTables(raster.source, G);
      nR = t.nb; oRings = nb;
      geomArr = new Uint32Array(nb + 3 * nR + nR * G);
      new Uint8Array(geomArr.buffer, 0, raster.ids.length).set(raster.ids);
      const f = new Float32Array(geomArr.buffer);
      f.set(t.binCdf, oRings); f.set(t.muLo, oRings + nR); f.set(t.muHi, oRings + 2 * nR); f.set(t.groupCdf, oRings + 3 * nR);
    } else if (conf) {
      const src = conformalSource(conf);
      nR = src.cdf.length; oRings = conf.sdf.length;
      geomArr = new Uint32Array(oRings + 4 * nR);
      const f = new Float32Array(geomArr.buffer);
      f.set(conf.sdf); f.set(src.x, oRings); f.set(src.y, oRings + nR); f.set(src.z, oRings + 2 * nR); f.set(src.cdf, oRings + 3 * nR);
    } else {
      const g = geom as BlanketGeometry;
      const rings = plasmaRings(g);
      nR = rings.R.length; oRings = g.sdf.length;
      geomArr = new Uint32Array(oRings + 3 * nR);
      const f = new Float32Array(geomArr.buffer);
      f.set(g.sdf); f.set(rings.R, oRings); f.set(rings.Z, oRings + nR); f.set(rings.cdf, oRings + 2 * nR);
    }

    const upload = (a: Float32Array | Uint32Array, label: string) => {
      const b = createStorageBuffer(device, a.byteLength, 0, label);
      device.queue.writeBuffer(b, 0, a as Float32Array<ArrayBuffer>);
      this.owned.push(b);
      return b;
    };
    const xsBuf = upload(xs, "neutron/xs");
    const muBuf = upload(muArr, "neutron/mu");
    const geomBuf = upload(geomArr, "neutron/geom");
    const nWg = Math.ceil(batch / NEUTRON_WORKGROUP);
    this.partials = createStorageBuffer(device, nWg * NACC * 4, 0, "neutron/partials");
    this.owned.push(this.partials);

    const g0 = raster || conf ? null : (geom as BlanketGeometry);
    const bb = g0?.blanket ?? { rmin: 0, rmax: mapCm, zmin: 0, zmax: mapCm };
    this.grid = { r0: bb.rmin, z0: bb.zmin, h: mapCm, nr: Math.ceil((bb.rmax - bb.rmin) / mapCm), nz: Math.ceil((bb.zmax - bb.zmin) / mapCm) };
    const spec = !raster && !conf ? opts.spectra ?? null : null;
    this.specLen = spec ? (4 + spec.n) * G : 0;
    const oSpec = this.grid.nr * this.grid.nz * 2;
    this.mapBuf = createStorageBuffer(device, (oSpec + this.specLen) * 4, 0, "neutron/map");
    this.owned.push(this.mapBuf);
    // groups whose lower edge is >= 0.1 MeV (edges ascend, groups descend)
    const edges = pack.groupEdgesEV;
    let gFast = 0;
    for (let g = 0; g < G; g++) if (edges[G - 1 - g]! >= 0.1e6) gFast = g + 1;
    const cellIdx: Record<string, number> = {};
    for (let i = 0; i < 12; i++) {
      if (raster) cellIdx[`cell${i}`] = i < names.length ? i : -1;
      else { const n = i < REGIONS.length ? fill[REGIONS[i]!] : undefined; cellIdx[`cell${i}`] = n ? names.indexOf(n) : -1; }
    }
    this.breed = raster
      ? (breeders ?? []).map((b) => { const k = names.indexOf(b); if (k < 0) throw new Error(`no region "${b}"`); return k; })
      : [REGIONS.indexOf("channel"), REGIONS.indexOf("blanket")];
    const box = (p: string, b?: { rmin: number; rmax: number; zmin: number; zmax: number }) =>
      ({ [`${p}Rmin`]: b?.rmin ?? 0, [`${p}Rmax`]: b?.rmax ?? 0, [`${p}Zmin`]: b?.zmin ?? 0, [`${p}Zmax`]: b?.zmax ?? 0 });
    const e = conf?.edges ?? g0?.layerEdges ?? [0, 0, 0, 0, 0];
    const grid = conf ?? g0;
    const ax = raster?.source.axis ?? [1, 0, 0];
    this.base = {
      G, nmu, nCell, dtGroup: pack.dtGroup, seed: 1, histOffset: 0, nHist: 0, nRings: nR,
      nr: raster ? raster.nr : grid!.nr, nz: raster ? raster.nz : grid!.nz, oWOut, oTrit, oKerma, oMaj, oRow, oRings, oTrG, oTrCdf,
      gFast, mapOn: this.noMap ? 0 : 1, mapNr: this.grid.nr, mapNz: this.grid.nz, splitMax: raster ? 0 : SPLIT_MAX, mode: raster ? 1 : conf ? 2 : 0,
      mapR0: this.grid.r0, mapZ0: this.grid.z0, mapH: this.grid.h, padE: 0,
      r0: grid?.r0 ?? 0, z0: raster ? raster.z0 : grid!.z0, h: raster ? raster.h : grid!.h, pad0: 0,
      ...box("b", g0?.blanket), ...box("t", g0?.tank), ...box("s", g0?.shield),
      ...box("c", conf ? { rmin: 0, rmax: conf.rMax, zmin: -conf.zMax, zmax: conf.zMax } : g0?.coil),
      e0: e[0], e1: e[1], e2: e[2], e3: e[3], e4: e[4], pad1: 0, pad2: 0, pad3: 0,
      ...cellIdx,
      srcAx: ax[0], srcAy: ax[1], srcAz: ax[2], srcZ: raster?.source.z ?? 0,
      oDmg, oHe, oAct, actOn: opts.activation ? 1 : 0,
      nphi: conf?.nphi ?? 1, nfp: conf?.nfp ?? 1, dphi: conf?.dphi ?? 0, e5: e[5] ?? 0,
      e6: e[6] ?? 0, e7: e[7] ?? 0, e8: e[8] ?? 0, padH: 0,
      ...portParams(opts.ports, g0),
      photonOn: this.photons ? 1 : 0, PG, nmuP, oMuP: this.photons ? oMuP : 0,
      oPY, oPRow, oPH, oPC, oPS, oPW, oPK, oPMaj, oPRowT, oPTrG, oPTrCdf, kappaP: opts.photonKappa ?? PHOTON_KAPPA,
      specOn: spec ? 1 : 0, oSpec, nSpecR: spec?.n ?? 0, specH: spec?.h ?? 1, specR0: spec?.r0 ?? 0, padS0: 0, padS1: 0, padS2: 0,
    };
    this.kernel = defineKernel(device, transportSpec(this.sens, this.photons));
    this.params = this.kernel.createUniform("P", this.base as never);
    this.owned.push(this.params);
    this.bound = this.kernel.bind({ P: this.params, xs: xsBuf, mu: muBuf, geom: geomBuf, partials: this.partials, map: this.mapBuf }, "neutron/transport");
  }

  /** Transports `histories` from history index 0 with `seed`, in dispatches of `batch`;
   * `onBatch` sees the running tallies after each (return false to stop early). With
   * `map` off the (R, Z) tally is skipped (it costs ~a third of the time). */
  async run(histories: number, seed = 1, onBatch?: (t: GpuTallies) => boolean | void, map = true, split = true): Promise<GpuTallies> {
    const tritium = new Float64Array(NREG), heatingEV = new Float64Array(NREG);
    const dmgEV = new Float64Array(NREG), heAtoms = new Float64Array(NREG);
    const phHeat = new Float64Array(NREG);
    const NACC = this.nacc;
    const SENS_TBR = baseOf(this.photons), SENS_TF = SENS_TBR + NSENS;
    const sT = this.sens ? new Float64Array(NSENS) : null, sF = this.sens ? new Float64Array(NSENS) : null;
    const mapAcc = map && !this.noMap ? new Float64Array(this.grid.nr * this.grid.nz * 2) : null;
    const specAcc = this.specLen ? new Float64Array(this.specLen) : null;
    const oSpec = this.grid.nr * this.grid.nz * 2;
    const Gc = this.actGc, actTrack = new Float64Array(NREG * Gc);
    let fastCoil = 0, fastFw = 0;
    const batchTBR: number[] = [], batchTF: number[] = [];
    const breed = this.breed;
    const snapshot = (n: number): GpuTallies => ({
      histories: n, tritium: tritium.map((v) => v / n), heatingEV: heatingEV.map((v) => v / n),
      dmgEV: dmgEV.map((v) => v / n), heAtoms: heAtoms.map((v) => v / n), actTrack: actTrack.map((v) => v / n),
      fastTrackCoil: fastCoil / n, fastTrackFw: fastFw / n, batchTBR, batchTF,
      map: mapAcc ? mapAcc.map((v) => v / n) : null,
      sensTBR: sT ? sT.map((v) => v / n) : null, sensTF: sF ? sF.map((v) => v / n) : null,
      photons: this.photons, photonHeatingEV: phHeat.map((v) => v / n),
      spectra: specAcc ? specAcc.map((v) => v / n) : null,
    });
    let done = 0;
    while (done < histories) {
      const n = Math.min(this.batch, histories - done);
      this.device.queue.writeBuffer(this.params, 0, PARAMS.pack({ ...this.base, seed, histOffset: done, nHist: n, mapOn: map && !this.noMap ? 1 : 0, splitMax: split && !this.raster ? SPLIT_MAX : 0 } as never));
      const enc = this.device.createCommandEncoder();
      if ((map && !this.noMap) || specAcc) enc.clearBuffer(this.mapBuf);
      const pass = enc.beginComputePass();
      this.bound.runLinear(pass, n);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      const nWg = Math.ceil(n / NEUTRON_WORKGROUP);
      const reads = [{ buffer: this.partials, byteLength: nWg * NACC * 4 }];
      if (mapAcc || specAcc) reads.push({ buffer: this.mapBuf, byteLength: this.mapBuf.size });
      const [p, m] = await readBuffers(this.device, reads);
      let bt = 0, bf = 0;
      for (let wg = 0; wg < nWg; wg++) {
        const o = wg * NACC;
        for (let r = 0; r < NREG; r++) {
          tritium[r] += p![o + r]!;
          heatingEV[r] += p![o + NREG + r]!;
          dmgEV[r] += p![o + DMG0 + r]!;
          heAtoms[r] += p![o + HE0 + r]!;
          for (let c = 0; c < Gc; c++) actTrack[r * Gc + c] += p![o + ACT0 + r * ACT_GC + c]!;
          if (this.photons) phHeat[r] += p![o + PH0 + r]!;
        }
        fastCoil += p![o + FAST_COIL]!;
        bf += p![o + FAST_COIL]!;
        fastFw += p![o + FAST_FW]!;
        for (const b of breed) bt += p![o + b]!;
        if (sT && sF) for (let q = 0; q < NSENS; q++) { sT[q] += p![o + SENS_TBR + q]!; sF[q] += p![o + SENS_TF + q]!; }
      }
      if (mapAcc && m) for (let k = 0; k < mapAcc.length; k++) mapAcc[k] += m[k]!;
      if (specAcc && m) for (let k = 0; k < specAcc.length; k++) specAcc[k] += m[oSpec + k]!;
      batchTBR.push(bt / n);
      batchTF.push(bf / n);
      done += n;
      if (onBatch?.(snapshot(done)) === false) break;
    }
    return snapshot(done);
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
