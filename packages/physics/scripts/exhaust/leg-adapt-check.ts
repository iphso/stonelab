// Adaptive-grid check: a detached uniform-tube state at N cells (adaptive), front width in cells,
// conservation after regrids, and the front's response to small c_z steps.
import { readFileSync } from "node:fs";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const ar = impurityCooling(JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8")).argon);
const N = Number(process.argv[2] ?? 200);
const czs = (process.argv[3] ?? "0.022,0.0222,0.0225,0.023,0.0235,0.024").split(",").map(Number);
const leg = new Leg1D({ length: 182.6, nCells: N, qUpstream: 6.6e9, nUpstream: 1e20, hydrogen: H, ionMass: 2.5, impurity: { cooling: ar, fraction: czs[0] } });
const t0 = performance.now();
const cross = (Tc: number) => { const p = leg.profile(); for (let i = leg.n - 2; i >= 0; i--) if (p.T[i] >= Tc) { const w = (Tc - p.T[i + 1]) / (p.T[i] - p.T[i + 1]); return leg.p.length - (leg.sc[i + 1] + w * (leg.sc[i] - leg.sc[i + 1])); } return 0; };
const cellsIn = (a: number, b: number) => { let c = 0; for (let i = 0; i < leg.n; i++) { const d = leg.p.length - leg.sc[i]; if (d >= a && d <= b) c++; } return c; };
for (const [k, cz] of czs.entries()) {
  leg.p.impurity!.fraction = cz;
  const t1 = performance.now();
  const r = leg.solveAdaptive({ dt0: k === 0 ? 1e-8 : 1e-6, maxSteps: 6000 });
  const d = leg.diagnostics();
  const f5 = cross(5), f50 = cross(50);
  console.log(`N=${N} cz=${(cz * 100).toFixed(2)}% front(5eV)=${f5.toFixed(3)} m  T=50 at ${f50.toFixed(3)} m  width ${(f50 - f5).toFixed(3)} m over ${cellsIn(f5, f50)} cells  Tt=${d.targetTemp.toFixed(2)} conv=${r.converged} regrids=${r.regrids} settled=${r.settled}  E-resid=${(d.balance.residual / d.balance.in).toExponential(1)} N-resid=${d.particleResidual.toExponential(1)}  ${((performance.now() - t1) / 1000).toFixed(0)} s`);
}
console.log(`total ${((performance.now() - t0) / 1000).toFixed(0)} s`);
