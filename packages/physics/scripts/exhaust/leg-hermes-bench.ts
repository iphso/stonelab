// Leg1D side of the Hermes-3 benchmark (its bench case): uniform 30 m tube,
// heat 50 MW/m^2 deposited uniformly over the first 10 m (as Hermes-3's 1-D examples do),
// n_up 5e19, R = 0.99, Te = Ti, fixed-fraction argon, ramped by continuation on an adaptive grid.
//   npx tsx scripts/exhaust/leg-hermes-bench.ts <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const atomic = JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8"));
const L = 30, Lx = 10, q = Number(process.env.Q ?? 5e7), nu = Number(process.env.NU ?? 5e19);
const czs = (process.env.CZS ?? "0,0.005,0.01,0.02,0.03,0.04,0.05,0.06,0.08").split(",").map(Number);
const leg = new Leg1D({
  length: L, nCells: 200, gridPacking: 0.6, qUpstream: q * 1e-4, nUpstream: nu, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5, ...(process.env.TWOT ? { twoTemperature: true, sheathModel: "kinetic" as const } : {}), ...(process.env.KZ ? { kappaZ: Number(process.env.KZ) } : {}), ...(process.env.DNEUT ? { neutralDiffusionFactor: () => Number(process.env.DNEUT) } : {}),
  impurity: { cooling: impurityCooling(atomic.argon), fraction: 0 },
  external: { energy: (s) => (s < Lx ? (q * (1 - 1e-4)) / Lx : 0) },
});

const out: unknown[] = [];
let first = true;
for (const cz of czs) {
  // Continuation toward the next ladder point: restore the last good state on failure and halve the step.
  let from = leg.p.impurity!.fraction, step = cz - from, ok = false;
  let good = Float64Array.from(leg.u), faces = Float64Array.from(leg.sf);
  for (let attempt = 0; attempt < 8 && !ok; attempt++) {
    leg.p.impurity!.fraction = step === 0 ? cz : from + step;
    const r = leg.solveAdaptive({ dt0: first ? 1e-8 : 1e-6, maxSteps: 20000, cycles: 4 });
    first = false;
    if (r.converged && balanceProblems(leg.diagnostics()).length === 0) {
      from = leg.p.impurity!.fraction; good = Float64Array.from(leg.u); faces = Float64Array.from(leg.sf);
      if (from === cz) ok = true; else step = cz - from;
    } else { leg.setFaces(faces); leg.u.set(good); step /= 2; }
  }
  if (!ok) { leg.setFaces(faces); leg.u.set(good); }
  const d = leg.diagnostics(), P = leg.profile();
  console.log(`cz=${(cz * 100).toFixed(1)}% ${ok ? "ok" : "NOT CONVERGED"} Tu=${d.upstreamTemp.toFixed(1)} Tiu=${d.upstreamIonTemp.toFixed(1)} Tt=${d.targetTemp.toFixed(2)} Tit=${d.targetIonTemp.toFixed(2)} nt=${(d.targetDensity / 1e20).toFixed(3)}e20 flux=${(d.targetFlux / 1e23).toFixed(3)}e23 qt=${(d.targetHeatFlux / 1e6).toFixed(2)}MW front=${d.frontDistance.toFixed(2)} fmom=${d.momentumLossFraction.toFixed(2)} resid=${(d.balance.residual / d.balance.in).toExponential(1)}`);
  out.push({ cz, converged: ok, diag: { upstreamTemp: d.upstreamTemp, targetTemp: d.targetTemp, upstreamIonTemp: d.upstreamIonTemp, targetIonTemp: d.targetIonTemp, targetDensity: d.targetDensity, targetFlux: d.targetFlux, targetHeatFlux: d.targetHeatFlux, frontDistance: d.frontDistance, momentumLossFraction: d.momentumLossFraction, balance: d.balance },
    s: Array.from(P.s), T: Array.from(P.T), n: Array.from(P.n), v: Array.from(P.v), nn: Array.from(P.nn), pImp: Array.from(P.pImpurity) });
}
writeFileSync(process.argv[2] ?? "leg-hermes-bench.json", JSON.stringify(out));
