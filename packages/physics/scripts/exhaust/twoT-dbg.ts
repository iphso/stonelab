import { readFileSync } from "node:fs";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const q = 5e7;
const leg = new Leg1D({ length: 30, nCells: 200, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: Number(process.env.NU ?? 1.5e19), hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5,
  twoTemperature: true, sheathModel: (process.env.SM ?? "kinetic") as "kinetic", external: { energy: (s) => (s < 10 ? (q * (1 - 1e-4)) / 10 : 0) } });
const f = new Float64Array(leg.u.length); leg.rhs(leg.u, f);
let bad = 0; for (let k = 0; k < f.length; k++) if (!Number.isFinite(f[k])) { if (bad++ < 5) console.log("nonfinite rhs at", k, "var", k % 5, "cell", Math.floor(k / 5)); }
console.log("nonfinite", bad, "sheath", leg.sheathGammas(20, 20));
for (const dt of [1e-8, 1e-9, 1e-10]) console.log("step", dt, JSON.stringify(leg.solver.step(Float64Array.from(leg.u), dt)));
const r = leg.solve({ dt0: 1e-8, maxSteps: 3000 }); const d = leg.diagnostics();
console.log("solve", JSON.stringify(r), "Te,u", d.upstreamTemp.toFixed(1), "Ti,u", d.upstreamIonTemp.toFixed(1), "Te,t", d.targetTemp.toFixed(2));
const leg2 = new Leg1D({ ...leg.p, twoTemperature: true });
let k = 0; const hist: Record<number, number> = {};
const r2 = leg2.solve({ dt0: 1e-8, maxSteps: 3000, onStep: (t, s) => { hist[s.newtonIterations] = (hist[s.newtonIterations] ?? 0) + 1; if (++k % 500 === 0) console.log(`k=${k} t=${t.toExponential(2)} dt=${s.dt.toExponential(1)} nw=${s.newtonIterations} steady=${leg2.solver.steadiness(leg2.u, 1e-3).toExponential(1)}`); } });
console.log("newton histogram", JSON.stringify(hist));
for (const dt of [1e-10, 2e-10, 1e-9]) {
  const u = Float64Array.from(leg2.u);
  const s = leg2.solver.step(u, dt);
  // where does the state change most (relative), and which variable?
  let m = 0, km = 0; for (let j = 0; j < u.length; j++) { const r = Math.abs(u[j] - leg2.u[j]) / Math.max(Math.abs(leg2.u[j]), [1e19, 1e22, 1e3, 1e16, 1e3][j % 5]); if (r > m) { m = r; km = j; } }
  console.log(`dt=${dt} conv=${s.converged} nw=${s.newtonIterations} res=${s.residual.toExponential(2)} maxRelChange=${m.toExponential(2)} var${km % 5} cell${Math.floor(km / 5)}`);
}
const P = leg2.profile(); const N = leg2.n;
for (const i of [0, 1, 2, N - 3, N - 2, N - 1]) console.log(`cell ${i} s=${P.s[i].toFixed(3)} n=${P.n[i].toExponential(2)} Te=${P.T[i].toFixed(2)} Ti=${P.Ti[i].toFixed(2)} v=${(P.v[i] / 1e3).toFixed(1)}km/s nn=${P.nn[i].toExponential(2)}`);
import { balanceProblems as bp } from "../../src/edge";
const leg3 = new Leg1D({ ...leg.p, twoTemperature: true });
const ra = leg3.solveAdaptive({ dt0: 1e-8, maxSteps: 20000, cycles: 4 });
const d3 = leg3.diagnostics();
console.log("adaptive", JSON.stringify({ conv: ra.converged, steps: ra.steps }), "problems:", bp(d3), JSON.stringify(d3.balance));
