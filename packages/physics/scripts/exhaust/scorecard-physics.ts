// Scorecard category 3: physics sanity trends for Leg1D (no impurity, uniform 30 m tube unless noted).
// Two-temperature (kinetic sheath, ion heat share FI, default 0.3) is the scorecard default since 2026-11-16; TWOT=0 runs single-T.
//   npx tsx scripts/exhaust/scorecard-physics.ts <tpm|ramp|grid> out.json
//  tpm : upstream T vs q_par*L at L = 15/30/60 m, n_u = NU (default 3e19, high recycling): expect slope 2/7 while
//        T_u >> T_t, and T_u^3.5 = T_t^3.5 + 3.5 q L / kappa0 (conduction integral) throughout.
//  ramp: target n, T, flux vs upstream n at fixed q (high-recycling n_t ~ n_u^3, then flux rollover).
//  grid: target T vs cell count at one attached high-recycling point (sheath set by env LEG_SHEATH).
// Every point records converged, balance residual and balanceProblems.
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, balanceProblems } from "../../src/edge";

const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const mode = process.argv[2], outPath = process.argv[3] ?? `scorecard-${mode}.json`;

function make(L: number, q: number, nu: number, nCells = 200) {
  return new Leg1D({ length: L, nCells, gridPacking: 0.6, qUpstream: q, nUpstream: nu, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3.5, ...(process.env.TWOT !== "0" ? { twoTemperature: true, sheathModel: "kinetic" as const, ionHeatFraction: Number(process.env.FI ?? 0.3) } : {}) });
}
function solve(leg: Leg1D, first: boolean) {
  const t0 = performance.now();
  const r = leg.solveAdaptive({ dt0: first ? 1e-8 : 1e-6, maxSteps: 20000, cycles: 4 });
  const d = leg.diagnostics();
  return {
    converged: r.converged, problems: balanceProblems(d), ms: performance.now() - t0,
    Tu: d.upstreamTemp, Tt: d.targetTemp, nt: d.targetDensity, flux: d.targetFlux, qt: d.targetHeatFlux,
    front: d.frontDistance, resid: d.balance.residual / d.balance.in,
  };
}
const out: Record<string, unknown>[] = [];
const log = (o: Record<string, unknown>) => { out.push(o); console.log(JSON.stringify(o)); };

if (mode === "tpm") {
  for (const L of [15, 30, 60]) {
    let first = true; const nu = Number(process.env.NU ?? 3e19); const leg = make(L, 1e7, nu);
    for (const q of [1e7, 2e7, 5e7, 1e8, 2e8, 5e8, 1e9]) {
      leg.p.qUpstream = q; log({ L, q, ...solve(leg, first) }); first = false;
    }
  }
} else if (mode === "ramp") {
  let first = true; const leg = make(30, 5e7, 5e18);
  for (const nu of [5e18, 7e18, 1e19, 1.4e19, 2e19, 2.8e19, 4e19, 5.6e19, 8e19, 1.1e20, 1.5e20, 2e20, 2.6e20, 3.4e20]) {
    leg.p.nUpstream = nu; log({ nu, ...solve(leg, first) }); first = false;
  }
} else if (mode === "grid") {
  for (const n of [50, 100, 200, 400, 800, 1600]) {
    const leg = make(30, 5e7, 1.5e19, n); log({ cells: n, sheath: process.env.LEG_SHEATH ?? "ghost", ...solve(leg, true) });
  }
} else throw new Error("mode: tpm | ramp | grid");
writeFileSync(outPath, JSON.stringify(out));
