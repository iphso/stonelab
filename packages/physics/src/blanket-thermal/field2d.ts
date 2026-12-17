// 2-D axisymmetric (R, Z) steady temperature field through the vacuum-vessel layers,
// driven by a transport heating map, cooled by the 1-D channel model.
//
//   inner band  W | inner Inconel: plasma surface flux on its face, film to the channel on its back
//   outer band  Be | outer Inconel: film to the channel on its face, bulk-blanket condition on its back
//
// Each band is a periodic ring of normal offsets from the Miller first-wall contour. The
// solve is ../thermal/axisym.ts: finite volumes, k(T) by Picard, multifrontal LU. Its
// poloidal cells line up one-to-one with the 1-D model's channel stations. Coupling:
//   1. the 1-D model (with the map's poloidal heating shape) gives bulk T and film h per station;
//   2. both bands are solved with those films;
//   3. the channel is re-marched with the heat the 2-D walls actually deliver at each station;
//   4. repeat 2-3 until the bulk temperatures move by < 1 mK.
//
// SUB-GRID ASSUMPTION (stated, and in ASSUMPTIONS): the map is on 2 cm cells, coarser
// than the 1 cm layers. So the map sets only each layer's POLOIDAL distribution: heat
// from map cells whose centre lies within half a map cell of that layer's depth band,
// binned by the nearest first-wall point, then smoothed poloidally (+-10 cm box by default). Each layer's
// TOTAL comes from the per-layer tallies, which resolve the layers exactly and include
// the photon redistribution. The depth profile inside a layer is the 1-D model's
// exp(-depth/lambda). The plasma surface flux stays poloidally uniform.

import { allocChannel, marchChannel } from "../thermal/channel.js";
import { BERYLLIUM, COOLANTS, INCONEL718, TUNGSTEN } from "../thermal/materials.js";
import { bandGeometry, boundary, offsetBand, solveAxisym, type AxisymSolution, type BandGeometry, type AxisymBand } from "../thermal/axisym.js";
import { allocSlab, solveSlab, type FaceBC, type SlabLayer } from "../thermal/slab.js";
import { GridSolver } from "../ehd/linsolve";
import { millerContour, millerPoints, millerProject, type MillerShape } from "./geometry.js";

const contourLength = (c: { ds: Float64Array }) => c.ds.reduce((a, b) => a + b, 0);
import { evaluate, VV_LAYERS, withDesign, type BlanketThermalDesign, type BlanketThermalResult, type LayerThicknesses, type VvLayer } from "./model.js";

/** The transport's (R, Z) tally grid, cm (same convention as the neutron module's MapGrid). */
export interface MapGrid { r0: number; z0: number; h: number; nr: number; nz: number }

export interface HeatingMap {
  /** Heating per map cell, any consistent unit (eV per source neutron is the transport's).
   * Cell (i, j) at data[stride * (j * nr + i)]. */
  data: ArrayLike<number>;
  /** 2 for the transport's interleaved [heat, tritium] array, 1 for heat only. */
  stride: number;
  grid: MapGrid;
}

export interface Field2DOptions {
  map?: HeatingMap | null;
  /** Poloidal cells = 2 x stationsPerBranch (lined up with the 1-D stations). */
  stationsPerBranch?: number;
  /** Radial cells per cm of solid. */
  cellsPerCm?: number;
  /** Poloidal smoothing of the map shape: half-width of a periodic box filter, metres
   * of first-wall arc (default 0.1 m; 0 = none). It filters the map's Monte Carlo noise
   * and the 2 cm cells' aliasing, and it sets the shortest heating feature resolved. */
  smoothHalfWidthM?: number;
  /** Grid for the exported field (cm). Default: 0.5 cm over the vessel's bounding box; null = no export. */
  exportGrid?: MapGrid | null;
  maxCoupling?: number;
}

export interface PeakAt { K: number; R: number; Z: number; t: number }

export interface Field2DResult {
  peaks: { w: PeakAt; inconelInner: PeakAt; be: PeakAt; inconelOuter: PeakAt };
  coolant: { outletK: number; branchOutletK: [number, number] };
  /** Per station (poloidal cell j, t increasing from the inlet): Miller t, R, Z at the
   * first wall, bulk T, film h, W face T, inner-Inconel peak (radial max), heat into the channel. */
  stations: { t: Float64Array; R: Float64Array; Z: Float64Array; bulkK: Float64Array; h: Float64Array; wFaceK: Float64Array; inconelPeakK: Float64Array; toChannelW: Float64Array };
  /** Poloidal heating shape used per layer at the station centres (area-weighted mean 1). */
  shape: Record<VvLayer, Float64Array>;
  /** Peak/mean of the raw (unsmoothed) and smoothed map shape of the W layer. */
  mapPeaking: { raw: number; smoothed: number } | null;
  /** The 1-D model run with the same poloidal heating shape (its peaks, for the 2-D vs 1-D comparison). */
  oneD: BlanketThermalResult;
  energy: { inputW: number; toChannelW: number; toBulkW: number; relResidual: number };
  /** Temperature field for drawing: MapGrid convention, T[j * nr + i] in K, NaN outside
   * the vessel; region per cell (1 fw, 2 vv_in, 3 channel (bulk T), 4 be, 5 vv_out, 0 none). */
  field: { grid: MapGrid; T: Float32Array; region: Int8Array } | null;
  iterations: { coupling: number; picardInner: number; picardOuter: number };
  mesh: { poloidal: number; radialInner: number; radialOuter: number; unknowns: number };
  timingMs: { shape: number; oneD: number; solve: number; export: number; total: number };
  warnings: string[];
}

// ------------------------------------------------------------------ map -> poloidal shape

interface MapProjection { key: string; cell: Int32Array; t: Float64Array; d: Float64Array; e: Float64Array; vol: Float64Array }
let projCache: MapProjection | null = null;

/** Project the map cells near the vessel onto the first wall (cached per geometry + grid). */
function projectMap(sh: MillerShape, total: number, g: MapGrid): MapProjection {
  const key = JSON.stringify([sh, total, g]);
  if (projCache && projCache.key === key) return projCache;
  const cell: number[] = [], ts: number[] = [], ds: number[] = [], es: number[] = [], vs: number[] = [];
  const hm = g.h / 100, margin = hm;
  // quick reject: outside the vessel's bounding box (+margin) or deep inside the plasma
  const rmin = sh.R0 - sh.a - total - margin, rmax = sh.R0 + sh.a + total + margin, zmax = sh.kappa * sh.a + total + margin;
  for (let j = 0; j < g.nz; j++) {
    const Z = (g.z0 + (j + 0.5) * g.h) / 100;
    if (Math.abs(Z) > zmax) continue;
    for (let i = 0; i < g.nr; i++) {
      const R = (g.r0 + (i + 0.5) * g.h) / 100;
      if (R < rmin || R > rmax) continue;
      const er = (R - sh.R0) / (sh.a + total), ez = Z / (sh.kappa * sh.a + total);
      if (er * er + ez * ez < 0.6) continue;
      const p = millerProject(sh, R, Z);
      if (p.d < -margin || p.d > total + margin) continue;
      // half-extent of the square cell projected on the wall normal
      const n = millerPoints(sh, Float64Array.of(p.t));
      cell.push(j * g.nr + i); ts.push(p.t); ds.push(p.d);
      es.push(0.5 * hm * (Math.abs(n.nR[0]) + Math.abs(n.nZ[0]))); vs.push(2 * Math.PI * R * hm * hm);
    }
  }
  projCache = { key, cell: Int32Array.from(cell), t: Float64Array.from(ts), d: Float64Array.from(ds), e: Float64Array.from(es), vol: Float64Array.from(vs) };
  return projCache;
}

function layerBands(L: LayerThicknesses): [number, number][] {
  const out: [number, number][] = [];
  let x = 0;
  for (const l of VV_LAYERS) { out.push([x, x + L[l]]); x += L[l]; }
  return out;
}

/** Per-layer poloidal shape on M bins of t (bin m covers t0 + [m, m+1) 2pi/M), mean 1
 * weighted by the bins' first-wall area; `smooth` = box half-width in bins (fractional). */
export function mapShapes(sh: MillerShape, L: LayerThicknesses, map: HeatingMap, t0: number, M: number, smooth: number): { shape: Float64Array[]; rawPeaking: number[]; smoothPeaking: number[] } {
  const bands = layerBands(L), total = bands[bands.length - 1][1];
  const pr = projectMap(sh, total, map.grid);
  // Each map cell spans [d - e, d + e] along the wall normal. Its heat is split among the
  // layers by depth overlap, and its volume is counted only over the material part
  // (depth > 0; plasma-side vacuum excluded). So each layer gets a heating DENSITY per
  // bin, and partial-volume dilution at the first wall cancels.
  const heatL = bands.map(() => new Float64Array(M)), volL = bands.map(() => new Float64Array(M));
  const twoPi = 2 * Math.PI;
  const ov = (a0: number, a1: number, b0: number, b1: number) => Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
  for (let q = 0; q < pr.cell.length; q++) {
    const heat = map.data[map.stride * pr.cell[q]];
    if (!(heat >= 0)) continue;
    const lo = pr.d[q] - pr.e[q], hi = pr.d[q] + pr.e[q], w = hi - lo;
    const mat = ov(lo, hi, 0, Infinity) / w;
    if (mat <= 0) continue;
    const m = Math.min(M - 1, Math.floor(((((pr.t[q] - t0) % twoPi) + twoPi) % twoPi) / twoPi * M));
    for (let l = 0; l < bands.length; l++) {
      const f = ov(lo, hi, bands[l][0], bands[l][1]) / w;
      if (f <= 0) continue;
      heatL[l][m] += (heat * f) / mat;
      volL[l][m] += pr.vol[q] * f;
    }
  }
  // per unit first-wall area of the bin
  const c = millerContour(sh, t0, t0 + twoPi, M);
  const shape: Float64Array[] = [], rawPeaking: number[] = [], smoothPeaking: number[] = [];
  for (let l = 0; l < bands.length; l++) {
    const dens = new Float64Array(M), sm = new Float64Array(M);
    for (let m = 0; m < M; m++) dens[m] = volL[l][m] > 0 ? heatL[l][m] / volL[l][m] : 0;
    // a bin no map cell reached takes its neighbours' mean
    for (let m = 0; m < M; m++) if (!(volL[l][m] > 0)) dens[m] = 0.5 * (dens[(m + M - 1) % M] + dens[(m + 1) % M]);
    // box filter of half-width `smooth` bins (fractional): bin k gets the share of its
    // extent [k - 1/2, k + 1/2] inside [-smooth, smooth]. Heat and volume are filtered
    // separately and then divided, so sparsely sampled bins do not add variance.
    const K = Math.ceil(smooth + 0.5);
    for (let m = 0; m < M; m++) {
      let hs = 0, vs = 0;
      for (let k = -K; k <= K; k++) {
        const w = smooth > 0 ? Math.max(0, Math.min(k + 0.5, smooth) - Math.max(k - 0.5, -smooth)) : (k === 0 ? 1 : 0);
        const mm = (m + k + M) % M;
        hs += w * heatL[l][mm]; vs += w * volL[l][mm];
      }
      sm[m] = vs > 0 ? hs / vs : dens[m];
    }
    const norm = (a: Float64Array) => {
      let num = 0, den = 0, mx = 0;
      for (let m = 0; m < M; m++) { num += a[m] * c.area[m]; den += c.area[m]; }
      const mean = num / den;
      if (!(mean > 0)) { a.fill(1); return 1; }
      for (let m = 0; m < M; m++) { a[m] /= mean; mx = Math.max(mx, a[m]); }
      return mx;
    };
    rawPeaking.push(norm(dens));
    smoothPeaking.push(norm(sm));
    shape.push(sm);
  }
  return { shape, rawPeaking, smoothPeaking };
}

/** Periodic linear interpolation of bin values (bin centres at t0 + (m + 0.5) 2pi/M). */
function interpBins(v: Float64Array, t0: number, t: number): number {
  const M = v.length, twoPi = 2 * Math.PI;
  const x = (((((t - t0) % twoPi) + twoPi) % twoPi) / twoPi) * M - 0.5;
  const m0 = Math.floor(x), f = x - m0;
  return v[(m0 + M) % M] * (1 - f) + v[(m0 + 1) % M] * f;
}

// ------------------------------------------------------------------ the 2-D solve

const LAYER_MATERIAL = [TUNGSTEN, INCONEL718, null, BERYLLIUM, INCONEL718] as const;
const LAYER_REGION = [1, 2, 3, 4, 5];

/** One side of the channel: the inner (fw, vv_in) or outer (be, vv_out) solid band.
 * Layers of zero thickness drop out of the mesh. Heat they still carry becomes a
 * surface flux on the band face they sit on, which is the thin-layer limit. If every
 * layer of a side is absent, `band` is null and that side is a per-station 1-D slab of
 * absent layers (films only). So a vanished wall leaves the channel coupled directly
 * to whatever remains: the plasma flux, or the bulk blanket through the two films. */
interface Side {
  ids: number[]; // VV layer indices in band order
  present: number[];
  band: AxisymBand | null;
  geom: BandGeometry | null;
  solver: GridSolver | null;
  depths: Float64Array; // ni+1, only when band
  rowLayer: Uint8Array; // per row: index into present
}
interface BandCache { key: string; nodes: { R: Float64Array; Z: Float64Array; nR: Float64Array; nZ: Float64Array }; faceArea: Float64Array; inner: Side; outer: Side }
let bandCache: BandCache | null = null;

function radialDepths(edges: number[], cellsPerCm: number): { depths: Float64Array; rowLayer: Uint8Array } {
  const d: number[] = [edges[0]], rl: number[] = [];
  for (let l = 0; l + 1 < edges.length; l++) {
    const t = edges[l + 1] - edges[l];
    // >= 2 cells per layer, but a layer thinner than two cells gets one (no sliver cells)
    const n = Math.max(t * 100 * cellsPerCm >= 2 ? 2 : 1, Math.round(t * 100 * cellsPerCm));
    for (let k = 1; k <= n; k++) { d.push(edges[l] + (t * k) / n); rl.push(l); }
  }
  return { depths: Float64Array.from(d), rowLayer: Uint8Array.from(rl) };
}

function buildSide(nodes: BandCache["nodes"], L: LayerThicknesses, ids: number[], start: number, cpc: number): Side {
  const present = ids.filter((l) => L[VV_LAYERS[l]] > 0);
  if (!present.length) return { ids, present, band: null, geom: null, solver: null, depths: new Float64Array(0), rowLayer: new Uint8Array(0) };
  const edges = [start];
  for (const l of present) edges.push(edges[edges.length - 1] + L[VV_LAYERS[l]]);
  const rd = radialDepths(edges, cpc);
  const band = offsetBand(nodes, rd.depths, true, present.map((l) => LAYER_MATERIAL[l]!), rd.rowLayer);
  const n = band.ni * band.nj, cellI = new Int32Array(n), cellJ = new Int32Array(n);
  for (let i = 0; i < band.ni; i++) for (let j = 0; j < band.nj; j++) { cellI[i * band.nj + j] = i; cellJ[i * band.nj + j] = j; }
  return { ids, present, band, geom: bandGeometry(band), solver: new GridSolver({ cellI, cellJ, ni: band.ni, nj: band.nj, periodicJ: true }), depths: rd.depths, rowLayer: rd.rowLayer };
}

function bands(d: BlanketThermalDesign, M: number, cpc: number): BandCache {
  const L = d.layers, t0 = d.channel.inletAngle;
  const key = JSON.stringify([d.shape, L, t0, M, cpc]);
  if (bandCache && bandCache.key === key) return bandCache;
  const ts = new Float64Array(M).map((_, j) => t0 + (2 * Math.PI * j) / M);
  const nodes = millerPoints(d.shape, ts);
  const faceArea = new Float64Array(M);
  for (let j = 0; j < M; j++) {
    const j1 = (j + 1) % M;
    faceArea[j] = Math.PI * (nodes.R[j] + nodes.R[j1]) * Math.hypot(nodes.R[j1] - nodes.R[j], nodes.Z[j1] - nodes.Z[j]);
  }
  bandCache = {
    key, nodes, faceArea,
    inner: buildSide(nodes, L, [0, 1], 0, cpc),
    outer: buildSide(nodes, L, [3, 4], L.fw + L.vv_in + L.channel, cpc),
  };
  return bandCache;
}

export function evaluate2D(design: BlanketThermalDesign, opts: Field2DOptions = {}): Field2DResult {
  const tStart = performance.now();
  const N = opts.stationsPerBranch ?? 96, M = 2 * N, cpc = opts.cellsPerCm ?? 4;
  const d = withDesign({ stationsPerBranch: N }, design), L = d.layers, t0 = d.channel.inletAngle;
  const fluid = COOLANTS[d.fluid];

  // 1. poloidal heating shapes
  let shapeBins: Float64Array[] | null = null, mapPeaking: Field2DResult["mapPeaking"] = null;
  if (opts.map) {
    const perim = contourLength(millerContour(d.shape, 0, 2 * Math.PI, 720));
    const smooth = (opts.smoothHalfWidthM ?? 0.1) / (perim / M);
    const ms = mapShapes(d.shape, L, opts.map, t0, M, smooth);
    shapeBins = ms.shape;
    mapPeaking = { raw: ms.rawPeaking[0], smoothed: ms.smoothPeaking[0] };
  }
  const layerShape = shapeBins ? (layer: VvLayer, t: number) => interpBins(shapeBins![VV_LAYERS.indexOf(layer)], t0, t) : undefined;
  const tShape = performance.now();

  // 2. the 1-D model with the same shape: channel state, heating totals, surface flux
  const r1 = evaluate(d, { layerShape });
  const tOneD = performance.now();
  const P = r1.derived.layerHeatingMW, qs = r1.derived.surfaceHeatFluxMWm2 * 1e6;
  const B = bands(d, M, cpc), A = B.faceArea;
  const sides = [B.inner, B.outer];

  // 3. heating: P_layer x shape(t) x exp(-depth/lambda) x volume per cell, renormalised per layer
  const lam = d.heatingDecayLengthM;
  const cellT = (j: number) => t0 + (2 * Math.PI * (j + 0.5)) / M;
  const shapeAt = (l: number, j: number) => (layerShape ? layerShape(VV_LAYERS[l], cellT(j)) : 1)
    * (1 + d.poloidalAsymmetry * Math.cos(Math.atan2(B.nodes.Z[j], B.nodes.R[j] - d.shape.R0)));
  /** Areal heating (W/m^2) of layer l at station j over the given per-station areas. */
  const areal = (l: number, area: ArrayLike<number>) => {
    const out = new Float64Array(M);
    let s = 0;
    for (let j = 0; j < M; j++) s += shapeAt(l, j) * area[j];
    const Pl = P[VV_LAYERS[l]] * 1e6;
    if (s > 0 && Pl !== 0) for (let j = 0; j < M; j++) out[j] = (Pl * shapeAt(l, j)) / s;
    return out;
  };
  const ob = d.outerBoundary;
  const sideData = sides.map((sd, si) => {
    const M_ = M;
    const bd = { inner: boundary(M_), outer: boundary(M_) };
    if (si === 0) bd.inner.q.fill(qs);
    if (si === 1) {
      if (ob.kind === "convective") { bd.outer.h.fill(ob.hWm2K); bd.outer.Tinf.fill(ob.TK); }
      else if (ob.kind === "fixed") { bd.outer.h.fill(1e9); bd.outer.Tinf.fill(ob.TK); }
    }
    let src = new Float64Array(0);
    if (sd.band) {
      const b = sd.band, g = sd.geom!, ni = b.ni;
      src = new Float64Array(ni * M_);
      sd.present.forEach((l, pi) => {
        const Pl = P[VV_LAYERS[l]] * 1e6;
        let i0 = -1;
        for (let i = 0; i < ni; i++) if (sd.rowLayer[i] === pi) { i0 = i; break; }
        let wsum = 0;
        for (let i = 0; i < ni; i++) {
          if (sd.rowLayer[i] !== pi) continue;
          const xi = 0.5 * (sd.depths[i] + sd.depths[i + 1]) - sd.depths[i0];
          const ex = Number.isFinite(lam) ? Math.exp(-xi / lam) : 1;
          for (let j = 0; j < M_; j++) { const c = i * M_ + j; src[c] = shapeAt(l, j) * ex * g.vol[c]; wsum += src[c]; }
        }
        if (wsum > 0) for (let i = 0; i < ni; i++) if (sd.rowLayer[i] === pi) for (let j = 0; j < M_; j++) src[i * M_ + j] *= Pl / wsum;
      });
      // absent layers' heat as a flux on the band face they sit on
      for (const l of sd.ids) {
        if (sd.present.includes(l)) continue;
        const atEnd = sd.ids.indexOf(l) > sd.ids.indexOf(sd.present[0]);
        const faceA = new Float64Array(M_).map((_, j) => g.aI[(atEnd ? ni : 0) * M_ + j]);
        const q = areal(l, faceA);
        const tgt = atEnd ? bd.outer.q : bd.inner.q;
        for (let j = 0; j < M_; j++) tgt[j] += q[j];
      }
    }
    // a vanished side: per-station slab of absent layers (they carry their areal heat)
    const zeroLayers: SlabLayer[] = sd.ids.map(() => ({ thickness: 0, material: INCONEL718, generation: 0, decayLength: Infinity }));
    const zeroG = sd.ids.map((l) => areal(l, A));
    return { bd, src, zeroLayers, zeroG };
  });
  const chW = areal(2, A); // channel FLiBe heating, straight into the coolant
  for (let j = 0; j < M; j++) chW[j] *= A[j];

  // station <-> cell: cell j < N is branch 1 station j; j >= N is branch 0 station 2N-1-j
  const stOf = (j: number) => (j < N ? N + j : 2 * N - 1 - j);
  const Tb = new Float64Array(M), h = new Float64Array(M);
  for (let j = 0; j < M; j++) { Tb[j] = r1.stations.bulkK[stOf(j)]; h[j] = r1.stations.h[stOf(j)]; }

  const branches = [millerContour(d.shape, t0, t0 - Math.PI, N), millerContour(d.shape, t0, t0 + Math.PI, N)];
  const xMid = L.fw + L.vv_in + L.channel / 2, dh = 2 * L.channel;
  const ci = millerContour(d.shape, t0, t0, 1);
  const inletFlowArea = 2 * Math.PI * L.channel * (ci.R[0] + ci.nR[0] * xMid);
  const mBr = r1.coolant.branchMassFlowKgS;
  const toCh = new Float64Array(M), toBulkJ = new Float64Array(M), wallIn = new Float64Array(M);
  const chan = [allocChannel(N), allocChannel(N)];
  const sol: (AxisymSolution | null)[] = [null, null];
  const slab = allocSlab(2);
  const outerRight: FaceBC = ob.kind === "convective" ? { kind: "convective", h: ob.hWm2K, T: ob.TK }
    : ob.kind === "fixed" ? { kind: "temperature", T: ob.TK } : { kind: "flux", q: 0 };
  /** Heat through a band face that is not the imposed flux: the film exchange (into the body > 0). */
  const film = (s: AxisymSolution, sd: Side, bd: { q: Float64Array }, outerFace: boolean, j: number) => {
    const f = (outerFace ? sd.band!.ni : 0) * M + j;
    return (outerFace ? s.Qouter[j] : s.Qinner[j]) - sd.geom!.aI[f] * bd.q[j];
  };
  let coupling = 0;
  const picard = [0, 0];
  const maxC = opts.maxCoupling ?? 8;
  for (; coupling < maxC; coupling++) {
    toCh.set(chW); toBulkJ.fill(0);
    for (let si = 0; si < 2; si++) {
      const sd = sides[si], dat = sideData[si];
      if (sd.band) {
        const film_ = si === 0 ? dat.bd.outer : dat.bd.inner;
        for (let j = 0; j < M; j++) { film_.h[j] = h[j]; film_.Tinf[j] = Tb[j]; }
        const s = solveAxisym({ band: sd.band, geom: sd.geom!, sourceW: dat.src, ...dat.bd }, { T0: sol[si]?.T ?? (si === 0 ? 1000 : 900), solver: sd.solver! });
        sol[si] = s; picard[si] += s.picard;
        for (let j = 0; j < M; j++) {
          if (si === 0) { toCh[j] -= film(s, sd, dat.bd.outer, true, j); wallIn[j] = s.Tface[j]; }
          else { toCh[j] -= film(s, sd, dat.bd.inner, false, j); toBulkJ[j] = -film(s, sd, dat.bd.outer, true, j); }
        }
      } else {
        for (let j = 0; j < M; j++) {
          dat.zeroLayers.forEach((zl, k) => { zl.generation = dat.zeroG[k][j]; });
          if (si === 0) {
            solveSlab(dat.zeroLayers, { kind: "flux", q: qs }, { kind: "convective", h: h[j], T: Tb[j] }, slab);
            toCh[j] += slab.qEnd[1] * A[j]; wallIn[j] = slab.tEnd[1];
          } else {
            solveSlab(dat.zeroLayers, { kind: "convective", h: h[j], T: Tb[j] }, outerRight, slab);
            toCh[j] += -slab.qStart[0] * A[j]; toBulkJ[j] = slab.qEnd[1] * A[j];
          }
        }
      }
    }
    // re-march the channel with the heat the walls deliver
    const prev = Tb.slice();
    for (let b = 0; b < 2; b++) {
      const c = branches[b];
      marchChannel({
        fluid, massFlow: mBr[b], inletK: d.channel.inletK, hydraulicDiameter: dh, correlation: d.channel.correlation,
        hMultiplier: d.multipliers.h, muMultiplier: d.multipliers.muFluid, kMultiplier: d.multipliers.kFluid,
        minorLossK: d.channel.minorLossK, minorLossArea: inletFlowArea, nSegments: N, corrector: true,
        segmentLength: (i) => c.ds[i],
        flowArea: (i) => 2 * Math.PI * L.channel * (c.R[i] + c.nR[i] * xMid),
        wallHeat: (i, T, conv) => {
          const j = b === 1 ? i : 2 * N - 1 - i;
          Tb[j] = T; h[j] = conv.h;
          return toCh[j];
        },
      }, chan[b]);
    }
    let dTb = 0;
    for (let j = 0; j < M; j++) dTb = Math.max(dTb, Math.abs(Tb[j] - prev[j]));
    if (dTb < 1e-3) { coupling++; break; }
  }
  const tSolve = performance.now();

  // peaks over each present layer's cells and radial faces (NaN for an absent layer)
  const peakOf = (l: number): PeakAt => {
    const sd = sides.find((x) => x.present.includes(l));
    if (!sd) return { K: NaN, R: NaN, Z: NaN, t: NaN };
    const s = sol[sides.indexOf(sd)]!, b = sd.band!, pi = sd.present.indexOf(l);
    let best = -Infinity, bi = 0, bj = 0, face = false;
    for (let i = 0; i < b.ni; i++) {
      if (sd.rowLayer[i] !== pi) continue;
      for (let j = 0; j < M; j++) {
        if (s.T[i * M + j] > best) { best = s.T[i * M + j]; bi = i; bj = j; face = false; }
        for (const fi of [i, i + 1]) { const T = s.Tface[fi * M + j]; if (T > best) { best = T; bi = fi; bj = j; face = true; } }
      }
    }
    const x = face ? sd.depths[bi] : 0.5 * (sd.depths[bi] + sd.depths[bi + 1]);
    const j1 = (bj + 1) % M;
    const R = 0.5 * (B.nodes.R[bj] + B.nodes.R[j1]) + x * 0.5 * (B.nodes.nR[bj] + B.nodes.nR[j1]);
    const Z = 0.5 * (B.nodes.Z[bj] + B.nodes.Z[j1]) + x * 0.5 * (B.nodes.nZ[bj] + B.nodes.nZ[j1]);
    return { K: best, R, Z, t: cellT(bj) % (2 * Math.PI) };
  };
  const peaks = { w: peakOf(0), inconelInner: peakOf(1), be: peakOf(3), inconelOuter: peakOf(4) };

  // stations
  const st = {
    t: new Float64Array(M), R: new Float64Array(M), Z: new Float64Array(M), bulkK: Tb, h,
    wFaceK: wallIn, inconelPeakK: new Float64Array(M).fill(NaN), toChannelW: toCh,
  };
  const sdI = B.inner, incRow = sdI.present.indexOf(1);
  for (let j = 0; j < M; j++) {
    st.t[j] = cellT(j); st.R[j] = 0.5 * (B.nodes.R[j] + B.nodes.R[(j + 1) % M]); st.Z[j] = 0.5 * (B.nodes.Z[j] + B.nodes.Z[(j + 1) % M]);
    if (incRow < 0) continue;
    const s = sol[0]!, ni = sdI.band!.ni, i0 = sdI.rowLayer.indexOf(incRow);
    let m = -Infinity;
    for (let i = i0; i <= ni; i++) m = Math.max(m, s.Tface[i * M + j]);
    for (let i = i0; i < ni; i++) m = Math.max(m, s.T[i * M + j]);
    st.inconelPeakK[j] = m;
  }

  // energy: every source and imposed flux vs what reaches the channel and the bulk
  let inputW = 0, toBulk = 0, toChannel = 0;
  sides.forEach((sd, si) => {
    const dat = sideData[si];
    if (sd.band) {
      for (let c = 0; c < dat.src.length; c++) inputW += dat.src[c];
      const g = sd.geom!, ni = sd.band.ni;
      for (let j = 0; j < M; j++) inputW += g.aI[j] * dat.bd.inner.q[j] + g.aI[ni * M + j] * dat.bd.outer.q[j];
    } else {
      for (let j = 0; j < M; j++) { inputW += (si === 0 ? qs : 0) * A[j]; for (const G of dat.zeroG) inputW += G[j] * A[j]; }
    }
  });
  for (let j = 0; j < M; j++) { inputW += chW[j]; toBulk += toBulkJ[j]; toChannel += toCh[j]; }
  const outletK = (mBr[0] * chan[0].outletK + mBr[1] * chan[1].outletK) / (mBr[0] + mBr[1]);

  // field export
  const tEx = performance.now();
  const field = opts.exportGrid === null ? null : exportField(B, sol, Tb, L, opts.exportGrid ?? defaultExportGrid(d.shape, L));
  const tEnd = performance.now();

  const warnings = [...r1.warnings];
  const relRes = (inputW - toChannel - toBulk) / inputW;
  const resOk = sol.every((s) => !s || Math.abs(s.energyResidual) < 1e-8);
  if (!(Math.abs(relRes) < 1e-8) || !resOk) warnings.push(`2-D energy balance not closed (rel. residual ${relRes.toExponential(2)}): linear solve inaccurate, results unreliable`);
  if (coupling >= maxC) warnings.push("channel/wall coupling did not reach 1 mK");
  const shape = {} as Record<VvLayer, Float64Array>;
  VV_LAYERS.forEach((l, li) => { shape[l] = new Float64Array(M).map((_, j) => shapeAt(li, j)); });
  const nI = B.inner.band?.ni ?? 0, nO = B.outer.band?.ni ?? 0;
  return {
    peaks, coolant: { outletK, branchOutletK: [chan[0].outletK, chan[1].outletK] }, stations: st, shape, mapPeaking, oneD: r1,
    energy: { inputW, toChannelW: toChannel, toBulkW: toBulk, relResidual: relRes },
    field, iterations: { coupling, picardInner: picard[0], picardOuter: picard[1] },
    mesh: { poloidal: M, radialInner: nI, radialOuter: nO, unknowns: (nI + nO) * M },
    timingMs: { shape: tShape - tStart, oneD: tOneD - tShape, solve: tSolve - tOneD, export: tEnd - tEx, total: tEnd - tStart },
    warnings,
  };
}

export function defaultExportGrid(sh: MillerShape, L: LayerThicknesses, h = 0.5): MapGrid {
  const tot = (L.fw + L.vv_in + L.channel + L.be + L.vv_out) * 100 + 1;
  const r0 = Math.floor((sh.R0 - sh.a) * 100 - tot), r1 = Math.ceil((sh.R0 + sh.a) * 100 + tot);
  const z1 = Math.ceil(sh.kappa * sh.a * 100 + tot);
  return { r0, z0: -z1, h, nr: Math.ceil((r1 - r0) / h), nz: Math.ceil((2 * z1) / h) };
}

/** Rasterise the bands (and the channel gap, at its bulk T) onto a MapGrid. */
function exportField(B: BandCache, sol: (AxisymSolution | null)[], Tb: Float64Array, L: LayerThicknesses, g: MapGrid): NonNullable<Field2DResult["field"]> {
  const T = new Float32Array(g.nr * g.nz).fill(NaN), region = new Int8Array(g.nr * g.nz);
  const M = Tb.length, N = B.nodes;
  const quad = (Ra: number[], Za: number[], val: number, reg: number) => {
    const rmin = Math.min(...Ra) * 100, rmax = Math.max(...Ra) * 100, zmin = Math.min(...Za) * 100, zmax = Math.max(...Za) * 100;
    const i0 = Math.max(0, Math.ceil((rmin - g.r0) / g.h - 0.5)), i1 = Math.min(g.nr - 1, Math.floor((rmax - g.r0) / g.h - 0.5));
    const j0 = Math.max(0, Math.ceil((zmin - g.z0) / g.h - 0.5)), j1 = Math.min(g.nz - 1, Math.floor((zmax - g.z0) / g.h - 0.5));
    for (let j = j0; j <= j1; j++) {
      const z = (g.z0 + (j + 0.5) * g.h) / 100;
      for (let i = i0; i <= i1; i++) {
        const r = (g.r0 + (i + 0.5) * g.h) / 100;
        let pos = 0, neg = 0;
        for (let k = 0; k < 4; k++) {
          const k1 = (k + 1) & 3, cr = (Ra[k1] - Ra[k]) * (z - Za[k]) - (Za[k1] - Za[k]) * (r - Ra[k]);
          if (cr > 0) pos++; else if (cr < 0) neg++;
        }
        if (pos === 0 || neg === 0) { T[j * g.nr + i] = val; region[j * g.nr + i] = reg; }
      }
    }
  };
  const node = (depth: number, j: number): [number, number] => [N.R[j] + depth * N.nR[j], N.Z[j] + depth * N.nZ[j]];
  [B.inner, B.outer].forEach((sd, si) => {
    const s = sol[si];
    if (!sd.band || !s) return;
    for (let i = 0; i < sd.band.ni; i++) for (let j = 0; j < M; j++) {
      const j1 = (j + 1) % M, d0 = sd.depths[i], d1 = sd.depths[i + 1];
      const p = [node(d0, j), node(d0, j1), node(d1, j1), node(d1, j)];
      quad(p.map((x) => x[0]), p.map((x) => x[1]), s.T[i * M + j], LAYER_REGION[sd.present[sd.rowLayer[i]]]);
    }
  });
  const a = L.fw + L.vv_in, c = a + L.channel;
  for (let j = 0; j < M; j++) {
    const j1 = (j + 1) % M, p = [node(a, j), node(a, j1), node(c, j1), node(c, j)];
    quad(p.map((x) => x[0]), p.map((x) => x[1]), Tb[j], 3);
  }
  return { grid: g, T, region };
}
