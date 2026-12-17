// Hermes-3 benchmark tube: trace c_Ar(front) with traceFront (robust through the onset cliff),
// for comparison with Hermes' (c_Ar, front) points. Env: TWOT=1 (two-temperature, kinetic sheath),
// KZ (kappa_Z; 2.17 = Hermes-effective kappa_e, diagnostic), FMAX.
//   npx tsx scripts/exhaust/bench-front.ts out.json
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D, traceFront } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const argon = impurityCooling(JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8")).argon);
const q = 5e7;
const leg = new Leg1D({ length: 30, nCells: 200, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: Number(process.env.NU ?? 1.5e19), hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5,
  ...(process.env.TWOT ? { twoTemperature: true, sheathModel: "kinetic" as const } : {}), ...(process.env.KZ ? { kappaZ: Number(process.env.KZ) } : {}),
  impurity: { cooling: argon, fraction: 0 }, external: { energy: (s) => (s < 10 ? (q * (1 - 1e-4)) / 10 : 0) } });
// fixed-c_Ar ramp to just before onset (T_t < 6 eV), restoring on failure
leg.solveAdaptive({ dt0: 1e-8, maxSteps: 20000, cycles: 4 });
let cz = 0, dc = 0.0025;
while (leg.diagnostics().targetTemp > 6 && dc > 1e-5) {
  const good = Float64Array.from(leg.u), faces = Float64Array.from(leg.sf);
  leg.p.impurity!.fraction = cz + dc;
  const r = leg.solveAdaptive({ dt0: 1e-6, maxSteps: 20000, cycles: 3 });
  if (r.converged && leg.diagnostics().targetTemp > 3) { cz += dc; if (leg.diagnostics().targetTemp < 12) dc = Math.min(dc, 0.001); }
  else { leg.setFaces(faces); leg.u.set(good); leg.p.impurity!.fraction = cz; dc /= 2; }
}
console.log(`onset approach: c_Ar ${(cz * 100).toFixed(3)}%, T_t ${leg.diagnostics().targetTemp.toFixed(2)}`);
const tr = traceFront(leg, { fmax: Number(process.env.FMAX ?? 20), onPoint: (p) => console.log(`front=${p.front.toFixed(2)} cz=${(p.cz * 100).toFixed(4)}% Tt=${p.targetTemp.toFixed(2)} Tu=${p.upstreamTemp.toFixed(1)}`) });
writeFileSync(process.argv[2], JSON.stringify(tr));
console.log(`done: reached ${tr.reached.toFixed(2)} m`);
