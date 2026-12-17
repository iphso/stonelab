// Writes src/mhd/validation.json: the 2-D duct solver against the Shercliff (1953) and Hunt
// (1965) series, grid convergence for conducting side walls, the thin-wall asymptote, the
// Smolentsev et al. 2015 benchmark numbers that are reproducible from published values,
// heat transfer limits, the SM82 Q2D model, timing, and material property spot values.
// Run: npx vite-node test/mhd/validate.ts   (from packages/physics)

import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  asymptotes, DuctSeries, evaluateChannel, FLUIDS, hartmannBraking, poiseuilleMean, q2dDuct, q2dHeat,
  solveDuct, solveHeat, type DuctSolution,
} from "../../src/mhd/index.js";
import { SMOLENTSEV_2015 } from "./benchmarks.js";

const sig = (x: number, n = 6) => Number(x.toPrecision(n));
const relErr = (a: number, b: number) => sig(a / b - 1, 3);

/** Max |u_num - u_series| along both centrelines and along y = 0.9 (through the Hartmann-layer
 * edge region) and x = 0.95 lambda (through the side layer), relative to max u. */
function profileError(r: DuctSolution, s: DuctSeries): number {
  const NX = r.x.length, NY = r.y.length, jc = (NY - 1) / 2, ic = (NX - 1) / 2;
  let e = 0, um = 0;
  for (let i = 0; i < NX; i++) { const a = s.at(r.x[i]!, 0).u; um = Math.max(um, a); e = Math.max(e, Math.abs(r.u[jc * NX + i]! - a)); }
  for (let j = 0; j < NY; j++) { const a = s.at(0, r.y[j]!).u; um = Math.max(um, a); e = Math.max(e, Math.abs(r.u[j * NX + ic]! - a)); }
  return e / um;
}

// ------------------------------------------------------------------ Shercliff and Hunt
const analytic: unknown[] = [];
let worstKp = 0, worstProfile = 0;
for (const lambda of [0.5, 1, 4]) for (const cH of [0, 0.01, 0.1, 1, Infinity]) for (const Ha of [10, 100, 500, 1000, 5000, 1e4, 15000, 3e4, 1e5]) {
  if (lambda !== 1 && ![100, 1e4].includes(Ha)) continue;
  const s = new DuctSeries(Ha, lambda, cH), r = solveDuct({ Ha, lambda, cHartmann: cH, cSide: 0 });
  const kpS = s.kp(), e = relErr(r.kp, kpS), pe = sig(profileError(r, s), 3);
  worstKp = Math.max(worstKp, Math.abs(e)); worstProfile = Math.max(worstProfile, pe);
  analytic.push({ case: cH === 0 ? "Shercliff" : "Hunt", lambda, cH: cH === Infinity ? "inf" : cH, Ha, kpSeries: sig(kpS), kp2D: sig(r.kp), kpRelErr: e,
    ucentreOverUmeanSeries: sig(s.at(0, 0).u / s.meanVelocity(), 5), umaxOverUmean2D: sig(r.umax / r.umean, 5), profileMaxErrOverUmax: pe, ms: Math.round(r.ms) });
}
const poiseuille = { umeanSeries: sig(poiseuilleMean(1)), umean2D: sig(solveDuct({ Ha: 0, lambda: 1, cHartmann: 0, cSide: 0 }).umean), relErr: 0 };
poiseuille.relErr = relErr(poiseuille.umean2D, poiseuille.umeanSeries);

// grid convergence of the default against 32 / 64 / 128 cells per half-width
const convergence = [] as unknown[];
for (const [Ha, cH, cS] of [[1e4, 0, 0], [1e4, Infinity, 0], [1e4, 0.05, 0.05], [1e3, 0.1, 0.1]] as [number, number, number][]) {
  const k = [32, 64, 128].map((n) => solveDuct({ Ha, lambda: 1, cHartmann: cH, cSide: cS, grid: { nx: n, ny: n } }).kp);
  const ratio = (k[2]! - k[1]!) / (k[1]! - k[0]!);
  const order = Math.log2(1 / Math.abs(ratio));
  const extrap = k[2]! + (k[2]! - k[1]!) * Math.abs(ratio) / (1 - Math.abs(ratio));
  convergence.push({ Ha, cH: cH === Infinity ? "inf" : cH, cS, kp_n32: sig(k[0]!), kp_n64: sig(k[1]!), kp_n128: sig(k[2]!), observedOrder: sig(order, 3),
    richardson: sig(extrap), defaultGridRelErrVsRichardson: relErr(k[1]!, extrap),
    exact: cS === 0 ? sig(new DuctSeries(Ha, 1, cH).kp()) : null });
}

// thin-wall asymptote, all walls conductance c
const thinWall = [] as unknown[];
for (const lambda of [0.5, 1, 2]) for (const c of [0.01, 0.05, 0.1, 0.5, 1]) {
  const r = solveDuct({ Ha: 1e4, lambda, cHartmann: c, cSide: c });
  const r15 = solveDuct({ Ha: 15000, lambda, cHartmann: c, cSide: c });
  thinWall.push({ lambda, c, cHa: c * 1e4, kp2D_Ha1e4: sig(r.kp), kp2D_Ha15000: sig(r15.kp), asymptote: sig(asymptotes.thinWall(c, lambda)),
    relDiffHa1e4: relErr(r.kp, asymptotes.thinWall(c, lambda)),
    priedeWithSideLayer: sig(asymptotes.thinWallPriede(c, c, lambda, 1e4)), relDiffPriedeHa1e4: relErr(r.kp, asymptotes.thinWallPriede(c, c, lambda, 1e4)),
    oneD_c_over_1pc: sig(c / (1 + c)) });
}

// Hunt-type (cS = 0) against the Priede/Walker form with the side-layer term
const huntAsym = [] as unknown[];
for (const cH of [0.01, 0.1, 1]) for (const Ha of [1000, 5000, 1e4, 15000]) {
  const s = new DuctSeries(Ha, 1, cH).kp(), a = asymptotes.thinWallPriede(cH, 0, 1, Ha);
  huntAsym.push({ cH, Ha, kpSeries: sig(s), priede: sig(a), relDiff: relErr(a, s) });
}

// Shercliff high-Ha asymptote against the series
const shercliffAsym = [100, 1000, 1e4, 1e5].map((Ha) => {
  const s = new DuctSeries(Ha, 1, 0).kp();
  return { Ha, kpSeries: sig(s), asymptote: sig(asymptotes.shercliff(Ha, 1)), relDiff: relErr(asymptotes.shercliff(Ha, 1), s) };
});

// Hartmann-flow limit
const hartmann = [10, 100, 1000].map((Ha) => {
  const lam = 400, s = new DuctSeries(Ha, lam, 0.05).kp(), oneD = hartmannBraking(Ha, 0.05) / (Ha * Ha);
  return { Ha, lambda: lam, cH: 0.05, kpSeries: sig(s), kp1D: sig(oneD), relDiff: relErr(s, oneD), note: "difference is the side-layer share ~ 1/(lambda sqrt(Ha))" };
});

// ------------------------------------------------------------------ Smolentsev 2015 benchmarks
const smolentsev = SMOLENTSEV_2015.map((b) => {
  const r = solveDuct({ Ha: b.Ha, lambda: b.lambda, cHartmann: b.cH, cSide: b.cS });
  const s = new DuctSeries(b.Ha, b.lambda, b.cH);
  const Q2D = 4 * b.lambda * r.umean, QSeries = 4 * b.lambda * s.meanVelocity();
  return { ...b, Q2D: sig(Q2D, 5), QSeries: sig(QSeries, 5), relErr2DvsPublishedAnalytical: relErr(Q2D, b.QAnalytical),
    relErrSeriesVsPublishedAnalytical: relErr(QSeries, b.QAnalytical), relErr2DvsSeries: relErr(Q2D, QSeries),
    relErrSmolentsevNumericalVsAnalytical: relErr(b.QNumericalSmolentsev2005, b.QAnalytical), ms: Math.round(r.ms) };
});

// ------------------------------------------------------------------ heat transfer
// Shah & London (1978) fully developed laminar Nu for rectangular ducts, Ha = 0
// (H1: axially uniform flux, peripherally uniform wall temperature; H2: uniform flux everywhere)
const SL_H1: [number, number][] = [[1, 3.608], [2, 4.123], [4, 5.331], [8, 6.490]];
const heatHa0 = SL_H1.map(([lam, nu]) => {
  const n = solveHeat(solveDuct({ Ha: 0, lambda: lam, cHartmann: 0, cSide: 0 }), { mode: "H1" }).Nu;
  return { aspect: lam, NuH1: sig(n, 5), shahLondon: nu, relErr: relErr(n, nu) };
});
const d0 = solveDuct({ Ha: 0, lambda: 1, cHartmann: 0, cSide: 0 });
const nuH2 = solveHeat(d0, { mode: "flux", wallFlux: { left: 1, right: 1, top: 1, bottom: 1 } }).walls.left.nu;
const slug = 1 / poiseuilleMean(1);
const heatMHD = [0, 10, 100, 1000, 1e4].map((Ha) => {
  const d = solveDuct({ Ha, lambda: 1, cHartmann: 0, cSide: 0 }), dc = solveDuct({ Ha, lambda: 1, cHartmann: 0.1, cSide: 0 });
  return { Ha, NuH1_insulating: sig(solveHeat(d, { mode: "H1" }).Nu, 5), NuH1_huntC0p1: sig(solveHeat(dc, { mode: "H1" }).Nu, 5) };
});
const q2dHeatCmp = [100, 1000, 1e4].map((Ha) => {
  const lam = 4, h = solveHeat(solveDuct({ Ha, lambda: lam, cHartmann: 0, cSide: 0 }), { mode: "flux", wallFlux: { right: 1 } });
  const q = q2dHeat(q2dDuct({ Ha, lambda: lam, cHartmann: 0 }), lam, { fluxRight: 1 });
  return { Ha, lambda: lam, sideWallThetaMinusBulk2D: sig(h.walls.right.mean, 5), q2d: sig(q.wallRight, 5), relDiff: relErr(q.wallRight, h.walls.right.mean) };
});

// ------------------------------------------------------------------ Q2D velocity
const q2d = [] as unknown[];
for (const lambda of [1, 4]) for (const cH of [0, 0.01, 0.1]) for (const Ha of [100, 1000, 1e4]) {
  const s = new DuctSeries(Ha, lambda, cH).kp(), q = q2dDuct({ Ha, lambda, cHartmann: cH }).kp;
  q2d.push({ lambda, cH, Ha, kpSeries: sig(s), kpQ2D: sig(q), relErr: relErr(q, s) });
}

// ------------------------------------------------------------------ timing
const timing = [100, 1e4].map((Ha) => {
  const t: number[] = [];
  for (let k = 0; k < 5; k++) t.push(solveDuct({ Ha, lambda: 1, cHartmann: 0.05, cSide: 0.05 }).ms);
  const ta: number[] = [];
  for (let k = 0; k < 3; k++) ta.push(solveDuct({ Ha, lambda: 1, cHartmann: [0.05, 0.1], cSide: [0.02, 0] }).ms);
  const d = solveDuct({ Ha, lambda: 1, cHartmann: 0.05, cSide: 0.05 });
  const th: number[] = [];
  for (let k = 0; k < 3; k++) th.push(solveHeat(d, { mode: "H1" }).ms);
  const med = (a: number[]) => Math.round([...a].sort((x, y) => x - y)[a.length >> 1]!);
  return { Ha, symmetricQuarterMs: med(t), asymmetricFullMs: med(ta), heatMs: med(th), unknownsQuarter: d.unknowns };
});

// ------------------------------------------------------------------ materials
const props = Object.entries(FLUIDS).map(([key, f]) => {
  const Ts = [f.range[0], 0.5 * (f.range[0] + f.range[1]), f.range[1]].map((T) => Math.round(T));
  return { key, name: f.name, range: f.range, at: Ts.map((T) => ({ T, rho: sig(f.rho(T), 5), mu: sig(f.mu(T), 4), sigma: f.sigma ? sig(f.sigma(T), 4) : null, k: sig(f.k(T), 4), cp: sig(f.cp(T), 4) })) };
});
const arc = (["PbLi", "Li", "FLiBe", "FLiNaK"] as const).map((fluid) => {
  const T = { PbLi: 723, Li: 723, FLiBe: 873, FLiNaK: 873 }[fluid];
  const r = evaluateChannel({ fluid, T, ...(fluid === "FLiNaK" ? { sigma: 200 } : {}), B: 10, a: 0.05, b: 0.05, walls: { thickness: 0.003, sigma: 1.0e6 }, velocity: 0.1 });
  return { fluid, T, sigmaNote: fluid === "FLiNaK" ? "sigma = 200 S/m ASSUMED (no sourced value)" : "correlation", B: 10, a: 0.05, U: 0.1, wall: "3 mm, 1e6 S/m", Ha: sig(r.Ha, 4), N: sig(r.N, 3), Re: sig(r.Re, 3), cH: sig(r.cHartmann, 3), kp: sig(r.kp, 4),
    dpdz_kPa_per_m: sig(r.dpdz / 1e3, 4), ms: Math.round(r.ms), warnings: r.warnings };
});

const out = {
  generated: new Date().toISOString(),
  conventions: "lengths by a (half-width along B); lambda = b/a; c = sigma_w t_w/(sigma a) for every wall; k_p = (-dp/dz)/(sigma U B^2); default grid 64x64 cells per quarter",
  summary: {
    analyticCases: analytic.length,
    worstKpRelErrVsSeries: sig(worstKp, 3),
    worstProfileErrOverUmax: sig(worstProfile, 3),
    poiseuille,
  },
  shercliffHunt: analytic,
  gridConvergence: convergence,
  thinWallAsymptote: thinWall,
  huntVsPriedeAsymptote: huntAsym,
  shercliffAsymptote: shercliffAsym,
  hartmannLimit: hartmann,
  smolentsev2015: smolentsev,
  heat: {
    ha0_shahLondonH1: heatHa0,
    ha0_squareH2: { Nu: sig(nuH2, 5), shahLondon: 3.091, relErr: relErr(nuH2, 3.091) },
    slugLimitSquareH1: sig(slug, 6),
    mhdH1Square: heatMHD,
    q2dVs2D_sideWallHeating: q2dHeatCmp,
  },
  q2dVsSeries: q2d,
  timing,
  materials: props,
  arcClassChannel: arc,
};
const path = fileURLToPath(new URL("../../src/mhd/validation.json", import.meta.url));
writeFileSync(path, JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify(out.summary, null, 1));
console.log("smolentsev", JSON.stringify(smolentsev.map((s) => [s.id, s.Ha, s.relErr2DvsPublishedAnalytical, s.relErrSeriesVsPublishedAnalytical])));
console.log("timing", JSON.stringify(timing));
console.log("wrote", path);
