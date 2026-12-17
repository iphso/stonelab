import { readFileSync } from "node:fs";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const base = { length: 120, nCells: 80, qUpstream: 1e9, nUpstream: 3e19, hydrogen: H };
const one = new Leg1D(base); one.solve(); const d = one.diagnostics();
console.log(`1T: Tu=${d.upstreamTemp.toFixed(2)} Tt=${d.targetTemp.toFixed(2)} flux=${d.targetFlux.toExponential(3)}`);
for (const lnL of [12, 1e3, 1e5, 1e7, 1e9]) {
  const two = new Leg1D({ ...base, twoTemperature: true, coulombLog: lnL }); const r = two.solve(); const t = two.diagnostics();
  console.log(`2T lnL=${lnL.toExponential(0)} conv=${r.converged} Te,u=${t.upstreamTemp.toFixed(2)} Ti,u=${t.upstreamIonTemp.toFixed(2)} Te,t=${t.targetTemp.toFixed(2)} Ti,t=${t.targetIonTemp.toFixed(2)} flux=${t.targetFlux.toExponential(3)}`);
}
