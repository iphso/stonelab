// Trace the uniform Hermes-benchmark tube from a converged c_Ar into the next one, step by step.
import { readFileSync } from "node:fs";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const atomic = JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8"));
const L = 30, Lx = 10, q = 5e7, nu = Number(process.env.NU ?? 1.5e19);
const [cz0, cz1] = [Number(process.argv[2] ?? 0.015), Number(process.argv[3] ?? 0.0175)];
const leg = new Leg1D({
  length: L, nCells: 200, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: nu, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5,
  impurity: { cooling: impurityCooling(atomic.argon), fraction: 0 },
  external: { energy: (s) => (s < Lx ? (q * (1 - 1e-4)) / Lx : 0) },
});
for (let k = 0; k <= 6; k++) { leg.p.impurity!.fraction = (cz0 * k) / 6; leg.solveAdaptive({ dt0: k ? 1e-6 : 1e-8, maxSteps: 20000, cycles: 4 }); }
const show = (tag: string) => {
  const d = leg.diagnostics(), P = leg.profile(), N = leg.n;
  let iMin = 0; for (let i = 0; i < N; i++) if (P.T[i] < P.T[iMin]) iMin = i;
  let nMin = 0; for (let i = 0; i < N; i++) if (P.n[i] < P.n[nMin]) nMin = i;
  let nmax = 0; for (let i = 0; i < N; i++) nmax = Math.max(nmax, P.n[i]);
  const s = (i: number) => (L - P.s[i]).toFixed(2);
  let vmax = 0; for (let i = 0; i < N; i++) vmax = Math.max(vmax, -P.v[i] / Math.sqrt(2 * P.T[i] * 1.602e-19 / leg.mi));
  console.log(`${tag} backflowMach=${vmax.toFixed(2)} Tt=${d.targetTemp.toFixed(2)} Tu=${d.upstreamTemp.toFixed(1)} front=${d.frontDistance.toFixed(2)} minT=${P.T[iMin].toFixed(3)}@${s(iMin)}m minN=${(P.n[nMin] / 1e19).toFixed(3)}e19@${s(nMin)}m maxN=${(nmax / 1e19).toFixed(2)}e19 flux=${(d.targetFlux / 1e23).toFixed(2)}e23 v_t/cs ${(P.v[N - 1] / Math.sqrt(2 * P.T[N - 1] * 1.602e-19 / leg.mi)).toFixed(2)} ${balanceProblems(d).join(";")}`);
};
show(`start cz=${cz0}`);
leg.p.impurity!.fraction = cz1;
let k = 0;
const r = leg.solve({ dt0: 1e-6, maxSteps: Number(process.env.STEPS ?? 6000), regridEvery: 100, onStep: (t, st) => { if (++k % Number(process.env.EVERY ?? 250) === 0) show(`step ${k} t=${t.toExponential(2)} dt=${st.dt.toExponential(1)} nw=${st.newtonIterations}`); } });
console.log("result", r);
show("end");
if (process.env.DUMP) { const P = leg.profile(); for (let i = leg.n - 40; i < leg.n; i++) console.log((L - P.s[i]).toFixed(3), P.T[i].toFixed(3), (P.n[i] / 1e19).toFixed(3), (P.v[i] / 1e3).toFixed(2), (P.nn[i] / 1e19).toFixed(3)); }
