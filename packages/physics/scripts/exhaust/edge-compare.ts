/**
 * The yardstick for comparing converged edge-sol2d (EdgeSimulation) outputs: two paths to one case, a resolution
 * study, or an accelerated run against the unaccelerated reference (baseline).
 *
 *   npx tsx scripts/exhaust/edge-compare.ts REF.json RUN.json [RUN2.json ...]      (TOL=0.01: largest |rel diff| allowed)
 *
 * Per run: converged (the run's own ledger), iterations, the resolution row, and the quantities the acceptance tests use:
 *   T_t,peak      max over tubes of the target T_e (eV)
 *   fuel, leak, pumped     external fuelling, core leak, pumped nuclei (/s, full torus)
 *   q_perp,peak   max over tubes of P_band / A_band,omp x B_t / B_omp x sin(0.75 deg) (MW/m^2; Lore's incidence)
 *   lambda_q      X-point q_par (conduction e+i, convection, kinetic) vs midplane depth: exponential fit over tubes
 *                 <= 1.5 mm (Lore's "near-SOL" fit; depends on which depths a tube set samples), the same fit on a
 *                 common grid 0.1-1.5 mm (ln q interpolated; for comparing tube sets), and the integral width
 *                 int q dr / q_max (mm). PROFILE=1 prints the X-point q_par per tube.
 * Each RUN is compared with REF; a row fails when |RUN / REF - 1| > TOL. Exit code 1 if any comparison fails or any
 * file is not converged (ALLOW_UNCONVERGED=1 to compare anyway; such rows are marked).
 */
import { readFileSync } from "node:fs";
import { HydrogenRates } from "../../src/atomic";
import { TubeFan } from "../../src/edge/fan";
import { Leg1D } from "../../src/edge/leg1d";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
import { KAPPA_E0 } from "../../src/plasma/formulary";

const files = process.argv.slice(2);
if (files.length < 1) throw new Error("usage: edge-compare.ts REF.json [RUN.json ...]");
const TOL = Number(process.env.TOL ?? 0.01);
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const E = 1.602176634e-19, sinI = Math.sin((0.75 * Math.PI) / 180);
const fans = new Map<string, TubeFan>();

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function metrics(f: string): Record<string, any> {
  const r = JSON.parse(readFileSync(f, "utf8")), e = r.env;
  const key = `${e.geqdsk}|${e.dir}|${e.depthsMm.join(",")}`;
  if (!fans.has(key)) fans.set(key, new TubeFan(Equilibrium.fromGeqdsk(parseGeqdsk(readFileSync(e.geqdsk, "utf8"))), e.depthsMm.map((d: number) => d * 1e-3), { direction: e.dir, matching: e.phiX === false ? "poloidal" : "x-point" }));
  const fan = fans.get(key)!;
  const legs = r.checkpoint.legs as { sf: number[]; u: number[] }[];
  const qX: [number, number][] = [];
  fan.tubes.forEach((t, k) => {
    const leg = new Leg1D({ length: t.length, nCells: legs[k].sf.length - 1, area: t.area, qUpstream: 0, nUpstream: 1e20, hydrogen: H, ionMass: e.amu ?? 2, ...(e.twoT ? { twoTemperature: true } : {}) });
    leg.setFaces(Float64Array.from(legs[k].sf)); leg.u.set(legs[k].u);
    const P = leg.profile(), sX = t.xPointL[0];
    let i = 1; while (i < leg.n - 1 && leg.sc[i] < sX) i++;
    const ds = leg.sc[i] - leg.sc[i - 1], Te = 0.5 * (P.T[i] + P.T[i - 1]), Ti = 0.5 * (P.Ti[i] + P.Ti[i - 1]), n = 0.5 * (P.n[i] + P.n[i - 1]), v = 0.5 * (P.v[i] + P.v[i - 1]);
    qX.push([t.depth, -(KAPPA_E0 * Te ** 2.5 * (P.T[i] - P.T[i - 1]) + 60 * Ti ** 2.5 * (P.Ti[i] - P.Ti[i - 1])) / ds + 2.5 * n * v * (Te + Ti) * E + 0.5 * (e.amu ?? 2) * 1.66053907e-27 * n * v ** 3]);
  });
  const pts = qX.filter(([d, q]) => d <= 1.5e-3 && q > 0), m = pts.length;
  const sx = pts.reduce((a, p) => a + p[0], 0), sy = pts.reduce((a, p) => a + Math.log(p[1]), 0), sxx = pts.reduce((a, p) => a + p[0] ** 2, 0), sxy = pts.reduce((a, p) => a + p[0] * Math.log(p[1]), 0);
  const lamFit = -1 / ((m * sxy - sx * sy) / (m * sxx - sx * sx));
  // The same fit on a common radial grid (ln q interpolated between tube depths at 0.1, 0.15, ..., 1.5 mm): independent
  // of which depths a tube set samples, so tube sets can be compared (the plain fit moves with the sampling).
  const grid = Array.from({ length: 29 }, (_, k) => 1e-4 + k * 5e-5), lq = (r: number) => {
    let k = 0; while (k < qX.length - 2 && qX[k + 1][0] < r) k++;
    const [r0, q0] = qX[k], [r1, q1] = qX[k + 1], w = (r - r0) / (r1 - r0);
    return Math.log(Math.max(q0, 1e-30)) + w * (Math.log(Math.max(q1, 1e-30)) - Math.log(Math.max(q0, 1e-30)));
  };
  const gx = grid.reduce((a, r) => a + r, 0), gy = grid.reduce((a, r) => a + lq(r), 0), gxx = grid.reduce((a, r) => a + r * r, 0), gxy = grid.reduce((a, r) => a + r * lq(r), 0), G = grid.length;
  const lamGrid = -1 / ((G * gxy - gx * gy) / (G * gxx - gx * gx));
  let qint = 0;
  for (let k = 0; k < qX.length; k++) { const a = k === 0 ? 0 : qX[k - 1][0]; qint += (qX[k][0] - a) * (k === 0 ? qX[0][1] : 0.5 * (qX[k][1] + qX[k - 1][1])); }
  const qmax = Math.max(...qX.map((x) => x[1]));
  const qperp = (r.rows as { Pt: number }[]).map((row, k) => { const B = fan.tubes[k].tube.B; return ((row.Pt / fan.bandArea[k]) * (B[B.length - 1] / B[0]) * sinI) / 1e6; });
  const res = (r.ledger as { kind: string; rel: number; a: number; b: number }[]).find((x) => x.kind === "resolution");
  return {
    file: f, converged: r.converged, iteration: r.iteration, resolution: res ? Math.abs(Math.log(res.a / res.b)) : NaN,
    TtPeak: Math.max(...(r.rows as { Tt: number }[]).map((x) => x.Tt)), fuel: r.fuel, leak: r.leak, pumped: r.pumped,
    qPerpPeak: Math.max(...qperp), qParXPeak: qmax, lambdaFitMm: lamFit * 1e3, lambdaGridMm: lamGrid * 1e3, lambdaIntMm: (qint / qmax) * 1e3, qX: qX.map(([d, q]) => [Number((d * 1e3).toPrecision(3)), Number(q.toPrecision(3))]),
  };
}

const keys = ["TtPeak", "fuel", "leak", "pumped", "qPerpPeak", "qParXPeak", "lambdaFitMm", "lambdaGridMm", "lambdaIntMm"] as const;
const M = files.map(metrics);
let bad = false;
for (const m of M) {
  if (!m.converged && process.env.ALLOW_UNCONVERGED !== "1") bad = true;
  console.log(`${m.file}: ${m.converged ? "converged" : "NOT CONVERGED"}, iteration ${m.iteration}, resolution |ln(face/cell)| ${m.resolution.toFixed(3)}`);
  console.log("   " + keys.map((k) => `${k} ${Number(m[k]).toPrecision(5)}`).join("  "));
  if (process.env.PROFILE === "1") console.log("   X-point q_par (depth mm, W/m^2): " + m.qX.map(([d, q]: number[]) => `${d}:${q.toExponential(2)}`).join(" "));
}
const ref = M[0];
for (const m of M.slice(1)) {
  const d = keys.map((k) => [k, m[k] / ref[k] - 1] as const), worst = Math.max(...d.map(([, x]) => Math.abs(x)));
  if (worst > TOL) bad = true;
  console.log(`${m.file} vs REF: ` + d.map(([k, x]) => `${k} ${(100 * x).toFixed(2)}%`).join("  ") + `  -> worst ${(100 * worst).toFixed(2)}% ${worst <= TOL ? "PASS" : "FAIL"} (tol ${(100 * TOL).toFixed(1)}%)`);
}
process.exit(bad ? 1 : 0);
