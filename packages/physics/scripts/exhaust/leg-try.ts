// First run of the 1-D leg model on a straight tube at reactor-like upstream conditions.
import { readFileSync } from "node:fs";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const atomic = JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8"));
const cz = Number(process.argv[2] ?? 0);
const q = Number(process.argv[3] ?? 1e9);
const nu = Number(process.argv[4] ?? 1e20);
const leg = new Leg1D({ length: 120, qUpstream: q, nUpstream: nu, hydrogen: H, ionMass: 2,
  impurity: cz > 0 ? { cooling: impurityCooling(atomic.argon), fraction: cz } : undefined });
const t0 = performance.now();
let last = 0;
const r = leg.solve({ onStep: (t, s) => { if (performance.now() - last > 2000) { last = performance.now(); console.log(`t=${t.toExponential(2)} dt=${s.dt.toExponential(2)} it=${s.newtonIterations}`); } } });
console.log(r, `${((performance.now() - t0) / 1000).toFixed(1)} s, rhs calls ${leg.solver.rhsCalls}`);
const d = leg.diagnostics();
console.log(JSON.stringify(d, null, 1));
