// Front-position continuation with step control: first point by the gentle constrained march,
// then small front steps solved Newton-like (hard constraint, large dt) from the last converged
// state; restore and halve the step on failure.
//   npx tsx scripts/exhaust/front-cont.ts bench [fmax]
import { readFileSync } from "node:fs";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const argon = impurityCooling(JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8")).argon);
const fmax = Number(process.argv[3] ?? 15);
const q = 5e7;
const leg = new Leg1D({ length: 30, nCells: 200, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: 1.5e19, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5,
  impurity: { cooling: argon, fraction: 0 }, external: { energy: (s) => (s < 10 ? (q * (1 - 1e-4)) / 10 : 0) } });
for (let k = 0; k <= 5; k++) { leg.p.impurity!.fraction = (0.015 * k) / 5; leg.solveAdaptive({ dt0: k ? 1e-6 : 1e-8, maxSteps: 15000, cycles: 4 }); }
const t0 = performance.now();
let r = leg.solveAtFront(0.1, { dt0: 1e-6 });
if (!r.converged) throw new Error("first point failed");
const out: { front: number; cz: number; Tt: number; Tu: number }[] = [];
const rec = (f: number) => { const d = leg.diagnostics(); out.push({ front: f, cz: leg.p.impurity!.fraction, Tt: d.targetTemp, Tu: d.upstreamTemp }); console.log(`front=${f.toFixed(3)} cz=${(leg.p.impurity!.fraction * 100).toFixed(4)}% Tt=${d.targetTemp.toFixed(2)} Tu=${d.upstreamTemp.toFixed(1)} ${balanceProblems(d).join(";")} (${((performance.now() - t0) / 1000).toFixed(0)}s)`); };
rec(0.1);
let f = 0.1, df = 0.05, fails = 0;
while (f < fmax && df > 1e-3) {
  const good = Float64Array.from(leg.u), faces = Float64Array.from(leg.sf), cz = leg.p.impurity!.fraction;
  const next = Math.min(fmax, f + df);
  r = leg.solveAtFront(next, { dt0: Number(process.env.DT0 ?? 1e-3), tau: Number(process.env.TAU ?? 1e-6), maxStepChange: Number(process.env.CAP ?? 0.2), maxSteps: Number(process.env.MAXS ?? 400), cycles: 2 });
  if (r.converged && balanceProblems(leg.diagnostics()).length === 0) {
    f = next; rec(f); fails = 0;
    df = Math.min(df * 1.25, Math.max(0.05, 0.2 * f));
  } else {
    leg.setFaces(faces); leg.u.set(good); leg.p.impurity!.fraction = cz;
    df /= 2; fails++;
    console.log(`  step to ${next.toFixed(3)} failed (steps ${r.steps}); df -> ${df.toFixed(4)}`);
  }
}
console.log(JSON.stringify(out));
