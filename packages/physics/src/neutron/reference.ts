// CPU reference for the multigroup blanket transport: the algorithm the WGSL
// kernel implements, in f64, so the GPU port has something exact to match and
// the physics has something simple to check against OpenMC's multigroup mode.
//
// Fixed-source, 3D, axisymmetric geometry (BlanketGeometry), delta (Woodcock)
// tracking against a per-group global majorant -- region lookup is point-based,
// so no surface distances are ever needed. Collisions use implicit capture:
// the weight is scaled by nuSigmaS_out/sigmaT (absorption and (n,2n)-style
// multiplicity folded into one factor), then an outgoing group is sampled from
// the sparse P0 nu-scatter row and a cosine from that transfer's histogram. Russian roulette
// below w = 0.25 (0.001 in the tank wall, shield and coil). Tallies are collision estimators at every tentative collision
// (real or virtual): flux += w / sigmaMaj, which is unbiased for track length.
//
// Coupled n-gamma (when every cell in use carries the pack's photon extension): at each real
// neutron collision one photon is banked with the EXPECTED weight w * Y_g / sigma_t,g (Y_g =
// photons born per unit flux), its group sampled from the production row and its direction
// isotropic, then rouletted like a neutron and transported to completion before the neutron
// moves on, on its own random stream forked off the neutron's (the neutron's stream never
// advances for it, so neutron histories -- TBR, damage, fluence -- are bit-identical with
// photons on or off). The neutron then deposits its photon-free KERMA (MT301); the photon
// deposits its own heating per collision estimate. Photons fly by delta tracking too, but
// against a LOCAL majorant where they can: inside a sphere of radius safeDistance (no region
// boundary within it) the region's own sigma_t is a majorant, so every tentative collision is
// real; a flight past the sphere stops on it and starts over (memoryless). Near a boundary
// (safe radius under PHOTON_KAPPA global mean free paths) it falls back to the global
// majorant. Without that, a 30 keV photon in FLiBe would take ~1000 virtual steps per real
// collision against tungsten's majorant.

import type { Neutpack, MgCell } from "./neutpack.js";
import { BlanketGeometry, RasterGeometry, REGIONS, OUTSIDE, TF_FACE_CM, TF_HALF_H_CM } from "./geometry.js";

/** Safe-step photon tracking: use the region's own sigma_t inside the safe sphere when its
 * radius exceeds this many global-majorant mean free paths. */
export const PHOTON_KAPPA = 2;
/** Mixed into the neutron's PCG state to fork a photon's stream (gpu.ts uses the same). */
export const PHOTON_FORK = 0x6a09e667;

export interface TransportTallies {
  histories: number;
  /** flux[r * G + g], track length per source neutron (cm), by region and group. */
  flux: Float64Array;
  /** Per-region tritium atoms per source neutron. */
  tritium: Float64Array;
  /** Per-region local heating, eV per source neutron. */
  heatingEV: Float64Array;
  /** Per-history-batch TBR, for a standard error. */
  batchTBR: number[];
  /** Fast (>0.1 MeV) track length on the inboard TF face (gpu.ts TF_FACE_CM, TF_HALF_H_CM). */
  fastTrackCoil: number;
  /** Per-region photon part of heatingEV, eV per source neutron (zeros without photons). */
  photonHeatingEV: Float64Array;
  /** Whether photons were transported (else heating = local KERMA x photon_factor). */
  photons: boolean;
}

/** Photons are transported when every cell in use has photon data (and opts allow). */
export function photonsAvailable(pack: Neutpack, cells: (MgCell | null)[]): boolean {
  return !!pack.photon && cells.some((c) => c) && cells.every((c) => !c || !!c.photon);
}

/** Inboard importance for geometric splitting: one level per SPLIT_CM inward of the tank
 * wall's inner radius (within the tank's height), capped at SPLIT_MAX. A neutron moving
 * up a level splits into 2^dL copies of 1/2^dL weight; moving down, it survives with
 * probability 2^-dL at 2^dL weight. Unbiased; it buys TF-face counts. */
export const SPLIT_CM = 10, SPLIT_MAX = 6, SPLIT_STACK = 12;
export function splitLevel(geom: BlanketGeometry, R: number, Z: number): number {
  const t = geom.tank;
  if (R >= t.rmin || Z < t.zmin || Z >= t.zmax) return 0;
  return Math.min(SPLIT_MAX, Math.floor((t.rmin - R) / SPLIT_CM));
}

/** Material role filling each region; regions without one are void. */
export type RegionFill = Partial<Record<(typeof REGIONS)[number], string>>;

export const DEFAULT_FILL: RegionFill = {
  fw: "fw", vv_in: "vv_in", channel: "channel", be: "be", vv_out: "vv_out",
  blanket: "blanket", tank: "tank", shield: "shield", coil: "coil",
};

/** One 32-bit PCG-RXS-M-XS stream per history, seeded by hashing (seed, history):
 * the same integer arithmetic runs in WGSL (no u64 there), so the CPU reference and
 * the GPU kernel trace the same histories until f32 rounding parts them. */
export class HistoryRng {
  private s = 0;
  constructor(seed: number, history: number) {
    this.s = pcgHash((pcgHash(seed >>> 0) ^ (history >>> 0)) >>> 0);
  }
  nextU32(): number {
    this.s = (Math.imul(this.s, 747796405) + 2891336453) >>> 0;
    return pcgOut(this.s);
  }
  /** An independent stream for the k-th copy of a split particle (same hash on the GPU). */
  fork(k: number): HistoryRng {
    const r = Object.create(HistoryRng.prototype) as HistoryRng;
    r.s = pcgHash((this.s ^ Math.imul(k, 0x9e3779b9)) >>> 0);
    return r;
  }
  /** The photon stream banked at this point of the history (pcgHash(state ^ PHOTON_FORK)). */
  photonFork(): HistoryRng {
    const r = Object.create(HistoryRng.prototype) as HistoryRng;
    r.s = pcgHash((this.s ^ PHOTON_FORK) >>> 0);
    return r;
  }
  /** Uniform in (0, 1), 24 random bits so f32 on the GPU sees the same value. */
  next(): number {
    return ((this.nextU32() >>> 8) + 0.5) / 16777216;
  }
}

export function pcgOut(state: number): number {
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

export function pcgHash(x: number): number {
  return pcgOut((Math.imul(x >>> 0, 747796405) + 2891336453) >>> 0);
}

export interface PlasmaRings {
  R: Float64Array;
  Z: Float64Array;
  cdf: Float64Array;
}

/** DT source rings weighted by n^2 <sigma v>, identical to arc_model.plasma_source. */
export function plasmaRings(geom: BlanketGeometry, nRho = 12, nTheta = 24): PlasmaRings {
  const p = geom.p;
  const T0 = 27, aT = 1.5, an = 0.5, aPl = p.a - 3, sd = Math.asin(p.delta);
  const n = nRho * nTheta;
  const R = new Float64Array(n), Z = new Float64Array(n), w = new Float64Array(n);
  let k = 0;
  for (let i = 0; i < nRho; i++) {
    const r = (i + 0.5) / nRho;
    const T = T0 * Math.pow(1 - r * r, aT);
    const dens = Math.pow(1 - r * r, an);
    const sv = boschHaleDT(Math.max(T, 0.2));
    for (let j = 0; j < nTheta; j++) {
      const t = ((j + 0.5) / nTheta) * 2 * Math.PI;
      R[k] = p.R0 + r * aPl * Math.cos(t + sd * Math.sin(t));
      Z[k] = p.kappa * r * aPl * Math.sin(t);
      w[k] = dens * dens * sv * r * R[k];
      k++;
    }
  }
  const cdf = new Float64Array(n);
  let s = 0;
  for (let i = 0; i < n; i++) { s += w[i]; cdf[i] = s; }
  for (let i = 0; i < n; i++) cdf[i] /= s;
  return { R, Z, cdf };
}

export function boschHaleDT(T: number): number {
  const BG = 34.3827, mrc2 = 1124656.0;
  const C1 = 1.17302e-9, C2 = 1.51361e-2, C3 = 7.51886e-2, C4 = 4.60643e-3, C5 = 1.35e-2, C6 = -1.0675e-4, C7 = 1.366e-5;
  const theta = T / (1 - (T * (C2 + T * (C4 + T * C6))) / (1 + T * (C3 + T * (C5 + T * C7))));
  const xi = Math.cbrt((BG * BG) / (4 * theta));
  return C1 * theta * Math.sqrt(xi / (mrc2 * T * T * T)) * Math.exp(-3 * xi) * 1e-6;
}

/** Source tables of a PointSource on the group structure: cumulative bin strengths and
 * a group CDF per bin. Shared by the CPU reference and the GPU upload. */
export function pointSourceTables(src: RasterGeometry["source"], G: number) {
  const nb = src.bins.length;
  const binCdf = new Float64Array(nb), muLo = new Float64Array(nb), muHi = new Float64Array(nb);
  const groupCdf = new Float64Array(nb * G);
  let t = 0;
  const tot = src.bins.reduce((a, b) => a + b.strength, 0);
  src.bins.forEach((b, i) => {
    t += b.strength / tot; binCdf[i] = t; muLo[i] = b.muLo; muHi[i] = b.muHi;
    let c = 0;
    const gs = b.groupP.reduce((a, x) => a + x, 0);
    for (let g = 0; g < G; g++) { c += b.groupP[g]! / gs; groupCdf[i * G + g] = c; }
    groupCdf[i * G + G - 1] = 1;
  });
  binCdf[nb - 1] = 1;
  return { nb, binCdf, muLo, muHi, groupCdf };
}

/** Direction with cosine mu to `a` (unit), azimuth phi about it. */
export function aroundAxis(a: [number, number, number], mu: number, phi: number): [number, number, number] {
  // e1 = least-aligned basis axis orthogonalised against a; e2 = a x e1
  const k = Math.abs(a[0]) <= Math.abs(a[1]) && Math.abs(a[0]) <= Math.abs(a[2]) ? 0 : Math.abs(a[1]) <= Math.abs(a[2]) ? 1 : 2;
  const b: [number, number, number] = [0, 0, 0]; b[k] = 1;
  const d = b[0] * a[0] + b[1] * a[1] + b[2] * a[2];
  let e1: [number, number, number] = [b[0] - d * a[0], b[1] - d * a[1], b[2] - d * a[2]];
  const n = Math.hypot(...e1); e1 = [e1[0] / n, e1[1] / n, e1[2] / n];
  const e2: [number, number, number] = [a[1] * e1[2] - a[2] * e1[1], a[2] * e1[0] - a[0] * e1[2], a[0] * e1[1] - a[1] * e1[0]];
  const st = Math.sqrt(Math.max(0, 1 - mu * mu)), c = Math.cos(phi), sn = Math.sin(phi);
  return [mu * a[0] + st * (c * e1[0] + sn * e2[0]), mu * a[1] + st * (c * e1[1] + sn * e2[1]), mu * a[2] + st * (c * e1[2] + sn * e2[2])];
}

export function transportReference(
  pack: Neutpack, geom: BlanketGeometry | RasterGeometry, histories: number,
  opts: { seed?: number; fill?: RegionFill; batches?: number; breeders?: string[]; photons?: boolean; photonKappa?: number } = {},
): TransportTallies {
  const G = pack.G, nmu = pack.nmu;
  const raster = geom instanceof RasterGeometry ? geom : null;
  const fill = opts.fill ?? DEFAULT_FILL;
  const nReg = REGIONS.length;
  const cellOf: (MgCell | null)[] = raster
    ? REGIONS.map((_, i) => (i < raster.regionNames.length ? pack.cells.get(raster.regionNames[i]!) ?? null : null))
    : REGIONS.map((r) => {
      const name = fill[r];
      if (!name) return null;
      const c = pack.cells.get(name);
      if (!c) throw new Error(`neutpack has no cell "${name}" for region ${r}`);
      return c;
    });
  const sigMaj = new Float64Array(G);
  for (const c of cellOf) if (c) for (let g = 0; g < G; g++) sigMaj[g] = Math.max(sigMaj[g], c.sigmaT[g]);
  // coupled photons: analytic geometry only (the LIBRA rasters have no safe distance)
  const photons = (opts.photons ?? true) && !raster && photonsAvailable(pack, cellOf);
  if (opts.photons && !photons) throw new Error("photon transport needs a pack whose cells all carry photon data, on a BlanketGeometry");
  const PG = photons ? pack.photon!.P : 0, nmuP = photons ? pack.photon!.nmu : 0;
  const pMaj = new Float64Array(PG);
  if (photons) for (const c of cellOf) if (c) for (let h = 0; h < PG; h++) pMaj[h] = Math.max(pMaj[h], c.photon!.sigmaT[h]);
  const photonHeatingEV = new Float64Array(nReg);
  const bg = geom as BlanketGeometry;
  const kappa = opts.photonKappa ?? PHOTON_KAPPA;

  const flux = new Float64Array(nReg * G);
  const tritium = new Float64Array(nReg);
  const heatingEV = new Float64Array(nReg);
  const rings = raster ? null : plasmaRings(geom as BlanketGeometry);
  const pst = raster ? pointSourceTables(raster.source, G) : null;
  const seed = opts.seed ?? 1;
  const batches = opts.batches ?? 20;
  const breeders = raster
    ? (opts.breeders ?? []).map((n) => raster.regionNames.indexOf(n))
    : (opts.breeders ?? ["channel", "blanket"]).map((n) => REGIONS.indexOf(n as (typeof REGIONS)[number]));
  const batchTBR: number[] = [];
  const perBatch = Math.ceil(histories / batches);
  let prevT = 0;
  let fastCoil = 0;
  const edges = pack.groupEdgesEV;
  let gFast = 0;
  for (let k = 0; k < G; k++) if (edges[G - 1 - k]! >= 0.1e6) gFast = k + 1;

  /** One photon from a neutron collision at (x, y, z) in region reg (cell c, neutron group g),
   * weight wp, to its end; heating per collision estimate into heatingEV + photonHeatingEV. */
  const photonHistory = (x: number, y: number, z: number, reg: number, c: MgCell, g: number, wp: number, r: HistoryRng) => {
    const deep = (q: number) => q >= 7 && q <= 9;
    let wr = deep(reg) ? 0.001 : 0.25;
    if (wp < wr) { if (r.next() * wr < wp) wp = wr; else return; }
    const pc = c.photon!;
    const ug = r.next();
    const pend = pc.prodRowPtr[g + 1]! - 1;
    let e = pc.prodRowPtr[g]!;
    while (e < pend && pc.prodCdf[e]! < ug) e++;
    let h = pc.prodH[e]!;
    const mu0 = 2 * r.next() - 1, ph0 = 2 * Math.PI * r.next(), st0 = Math.sqrt(Math.max(0, 1 - mu0 * mu0));
    let ux = st0 * Math.cos(ph0), uy = st0 * Math.sin(ph0), uz = mu0;
    for (;;) {
      const smaj = pMaj[h]!;
      if (!(smaj > 0)) return; // a group no material in use interacts in (none is ever born there)
      const cc = cellOf[reg];
      const rho = bg.safeDistance(Math.hypot(x, y), z, reg);
      let sm = smaj, lim = Infinity;
      if (rho * smaj > kappa) { lim = rho; sm = cc ? cc.photon!.sigmaT[h]! : 0; }
      const s = sm > 0 ? -Math.log(r.next()) / sm : lim;
      if (s >= lim) {
        x += lim * ux; y += lim * uy; z += lim * uz;
        reg = geom.region(Math.hypot(x, y), z);
        if (reg === OUTSIDE) return;
        continue;
      }
      x += s * ux; y += s * uy; z += s * uz;
      reg = geom.region(Math.hypot(x, y), z);
      if (reg === OUTSIDE) return;
      const q = cellOf[reg];
      if (!q) continue;
      const qp = q.photon!;
      const fh = (wp / sm) * qp.kerma[h]!;
      heatingEV[reg] += fh; photonHeatingEV[reg] += fh;
      if (r.next() * sm >= qp.sigmaT[h]!) continue;
      wp *= qp.nuOut[h]! / qp.sigmaT[h]!;
      wr = deep(reg) ? 0.001 : 0.25;
      if (wp < wr) { if (r.next() * wr < wp) wp = wr; else return; }
      const u = r.next();
      const end = qp.rowPtr[h + 1]! - 1;
      let k = qp.rowPtr[h]!;
      while (k < end && qp.trCdf[k]! < u) k++;
      const mu = sampleMu(qp.muCdf, k * (nmuP + 1), nmuP, r.next(), r.next());
      [ux, uy, uz] = rotate(ux, uy, uz, mu, 2 * Math.PI * r.next());
      h = qp.trG[k]!;
    }
  };

  for (let h = 0; h < histories; h++) {
    const rng = new HistoryRng(seed, h);
    // ---- source
    let x: number, y: number, z: number, ux: number, uy: number, uz: number, g: number;
    if (pst && raster) {
      // point source on the axis: angle bin by strength, cosine uniform in the bin, group by the bin's spectrum
      const u = rng.next();
      let b = 0;
      while (b < pst.nb - 1 && pst.binCdf[b]! < u) b++;
      const mu = pst.muLo[b]! + (pst.muHi[b]! - pst.muLo[b]!) * rng.next();
      [ux, uy, uz] = aroundAxis(raster.source.axis, mu, 2 * Math.PI * rng.next());
      x = 0; y = 0; z = raster.source.z;
      const ug = rng.next();
      g = 0;
      while (g < G - 1 && pst.groupCdf[b * G + g]! < ug) g++;
    } else {
      const u = rng.next();
      let lo = 0, hi = rings!.cdf.length - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (rings!.cdf[m] < u) lo = m + 1; else hi = m; }
      const phi0 = 2 * Math.PI * rng.next();
      x = rings!.R[lo] * Math.cos(phi0); y = rings!.R[lo] * Math.sin(phi0); z = rings!.Z[lo];
      const mu0 = 2 * rng.next() - 1, ph = 2 * Math.PI * rng.next(), st = Math.sqrt(1 - mu0 * mu0);
      ux = st * Math.cos(ph); uy = st * Math.sin(ph); uz = mu0;
      g = pack.dtGroup;
    }
    let w = 1;
    let lvl = 0;
    let r = rng;
    const stack: { x: number; y: number; z: number; ux: number; uy: number; uz: number; g: number; w: number; lvl: number; r: HistoryRng }[] = [];

    for (;;) {
      for (;;) {
        // ---- geometric splitting / roulette, at the start of a step: the state here is
        // the fully processed outcome of the last event, so every copy is a valid
        // continuation (splitting at a tentative collision BEFORE deciding it lets the
        // copies skip that collision: +140% on the TF tally)
        const L = raster ? 0 : splitLevel(geom as BlanketGeometry, Math.hypot(x, y), z);
        if (L > lvl) {
          const n = 1 << (L - lvl);
          if (stack.length + n - 1 <= SPLIT_STACK) {
            w /= n;
            for (let k = 1; k < n; k++) stack.push({ x, y, z, ux, uy, uz, g, w, lvl: L, r: r.fork(k) });
          }
          lvl = L;
        } else if (L < lvl) {
          const p = 1 / (1 << (lvl - L));
          if (r.next() < p) { w /= p; lvl = L; } else break;
        }
        // ---- delta-tracking flight
        const sm = sigMaj[g];
        const s = -Math.log(r.next()) / sm;
        x += s * ux; y += s * uy; z += s * uz;
        const R = Math.hypot(x, y);
        const reg = geom.region(R, z);
        if (reg === OUTSIDE) break;
        const c = cellOf[reg];
        // collision estimator, every tentative collision
        const f = w / sm;
        flux[reg * G + g] += f;
        if (!raster && reg === 9 && g < gFast && R >= (geom as BlanketGeometry).shield.rmin - TF_FACE_CM && R < (geom as BlanketGeometry).shield.rmin && Math.abs(z) < TF_HALF_H_CM) fastCoil += f;
        if (!c) continue; // plasma and bore are void
        tritium[reg] += f * c.sigmaTritium[g];
        heatingEV[reg] += f * (photons ? c.photon!.kermaN[g] : c.kerma[g] * c.photonFactor);
        if (r.next() * sm >= c.sigmaT[g]) continue; // virtual collision
        // ---- real collision: bank one photon at the expected yield, transport it now
        if (photons) {
          const wp = (w * c.photon!.prodYield[g]) / c.sigmaT[g];
          if (wp > 0) photonHistory(x, y, z, reg, c, g, wp, r.photonFork());
        }
        // ---- implicit capture + multiplicity
        w *= c.nuScatterOut[g] / c.sigmaT[g];
        // roulette; deep (tank wall, shield, coil) the floor drops 250x for the TF tally
        const wr = !raster && reg >= 7 && reg <= 9 ? 0.001 : 0.25;
        if (w < wr) {
          if (r.next() * wr < w) w = wr; else break;
        }
        // outgoing group: scan this group's sparse transfer row
        const ug = r.next();
        const end = c.rowPtr[g + 1] - 1;
        let e = c.rowPtr[g];
        while (e < end && c.trCdf[e] < ug) e++;
        const h2 = c.trG[e];
        const mu = sampleMu(c.muCdf, e * (nmu + 1), nmu, r.next(), r.next());
        [ux, uy, uz] = rotate(ux, uy, uz, mu, 2 * Math.PI * r.next());
        g = h2;
      }
      const q = stack.pop();
      if (!q) break;
      ({ x, y, z, ux, uy, uz, g, w, lvl, r } = q);
    }

    if ((h + 1) % perBatch === 0 || h === histories - 1) {
      let t = 0;
      for (const b of breeders) t += tritium[b];
      const n = (h % perBatch) + 1;
      batchTBR.push((t - prevT) / n);
      prevT = t;
    }
  }
  for (let i = 0; i < flux.length; i++) flux[i] /= histories;
  for (let i = 0; i < nReg; i++) { tritium[i] /= histories; heatingEV[i] /= histories; }
  for (let i = 0; i < nReg; i++) photonHeatingEV[i] /= histories;
  return { histories, flux, tritium, heatingEV, batchTBR, fastTrackCoil: fastCoil / histories, photonHeatingEV, photons };
}

/** Cosine from a histogram CDF (nmu bins on [-1, 1]): bin by bisection, then
 * uniform inside the bin. */
export function sampleMu(cdf: Float32Array, base: number, nmu: number, u: number, v: number): number {
  let lo = 0, hi = nmu;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cdf[base + m] <= u) lo = m; else hi = m; }
  return -1 + ((lo + v) * 2) / nmu;
}

export function rotate(ux: number, uy: number, uz: number, mu: number, phi: number): [number, number, number] {
  const sinT = Math.sqrt(Math.max(0, 1 - mu * mu));
  const cp = Math.cos(phi), sp = Math.sin(phi);
  const a = Math.sqrt(Math.max(0, 1 - uz * uz));
  if (a > 1e-10) {
    return [
      mu * ux + (sinT * (ux * uz * cp - uy * sp)) / a,
      mu * uy + (sinT * (uy * uz * cp + ux * sp)) / a,
      mu * uz - sinT * a * cp,
    ];
  }
  const sgn = uz >= 0 ? 1 : -1;
  return [sinT * cp, sinT * sp, sgn * mu];
}

export function tbr(t: TransportTallies, breeders = ["channel", "blanket"]): { mean: number; stderr: number } {
  let m = 0;
  for (const b of breeders) m += t.tritium[REGIONS.indexOf(b as (typeof REGIONS)[number])];
  const n = t.batchTBR.length;
  const bm = t.batchTBR.reduce((a, b) => a + b, 0) / n;
  const v = t.batchTBR.reduce((a, b) => a + (b - bm) ** 2, 0) / Math.max(1, n - 1);
  return { mean: m, stderr: Math.sqrt(v / n) };
}
