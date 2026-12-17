/**
 * Leg1D + RadialExchange on the Hermes-3 2-D slab transport benchmark (its slab case, make_case.py):
 * N uniform tubes of width dr, no neutrals or impurities, particles + power (50/50 e/i) into tube 0 over s < sCore,
 * sheath at s = L, radial boundaries closed. Same D_perp / chi_perp (both species) as Hermes' anomalous_diffusion.
 *
 *   npx tsx scripts/exhaust/slab-bench.ts /path/to/case/spec.json [out.json]
 * env: CELLS (100), KZ (2.17 = Hermes' effective electron conductivity), TOL (steadiness, 1e-7), REGRID (steps between shared
 *      regrids, 0 = fixed grid). Solved as one implicit 2-D system (Sol2D).
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, Sol2D, addCoreSources } from "../../src/edge";

const spec = JSON.parse(readFileSync(process.argv[2], "utf8")) as { name: string; L: number; sCore: number; nx: number; dr: number; D: number; chi: number; Gin: number; qin: number; AA: number; far: string };
const out = process.argv[3] ?? process.argv[2].replace(/spec\.json$/, "leg1d.json");
const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../../test/plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));
const cells = Number(process.env.CELLS ?? 100), KZ = Number(process.env.KZ ?? 2.17);
const lam0 = 4e-3; // initial-guess density decay length
const legs = Array.from({ length: spec.nx }, (_, i) => {
  const r = (i + 0.5) * spec.dr;
  const leg = new Leg1D({
    length: spec.L, nCells: cells, gridPacking: 0.6, qUpstream: 1e3, nUpstream: 1.5e19 * Math.exp(-r / lam0), hydrogen: H, ionMass: spec.AA,
    recycling: 0, twoTemperature: true, sheathModel: "kinetic", kappaZ: KZ, upstreamPin: "fuel-only",
  });
  (leg.p as { nUpstream: number }).nUpstream = 1e8; // inert floor: all fuelling is the core source
  return leg;
});
// Warm start: each tube solved alone with a share of the source ~ exp(-r / 5 mm) (a guess at the coupled spread),
// then the real problem (everything into tube 0) is solved coupled.
{
  const share = legs.map((_, i) => Math.exp(-(i + 0.5) * spec.dr / 5e-3)), tot = share.reduce((a, b) => a + b, 0);
  legs.forEach((l, i) => { addCoreSources(l, { sCore: spec.sCore, particles: spec.Gin * share[i] / tot, power: spec.qin * share[i] / tot }); l.solve({ dt0: 1e-8, tol: 1e-6, maxSteps: 4000 }); l.p.external = undefined; });
}
addCoreSources(legs[0], { sCore: spec.sCore, particles: spec.Gin, power: spec.qin, ionFraction: 0.5 });
const tubes = legs.map((leg, i) => ({ leg, depth: (i + 0.5) * spec.dr, width: spec.dr, expansion: () => 1 }));
// Coupled implicit 2-D solve (Sol2D): cross-field exchange in the Jacobian.
const s2 = new Sol2D(tubes, { D: spec.D, chiE: spec.chi, chiI: spec.chi, far: spec.far === "closed" ? "closed" : { decay: Number(spec.far) } });
const t0 = performance.now();
let nstep = 0;
let r = s2.solve({ dt0: 1e-7, tol: Number(process.env.TOL ?? 1e-7), maxSteps: 4000, regridEvery: Number(process.env.REGRID ?? 0), onStep: (t, st) => { if (++nstep % 10 === 0) console.log(`  step ${nstep} t ${t.toExponential(2)} dt ${st.dt.toExponential(1)} newton ${st.newtonIterations} ${((performance.now() - t0) / 1000).toFixed(0)}s`); } });
console.log(`Sol2D: t ${r.t.toExponential(2)} steps ${r.steps} steadiness ${r.steadiness.toExponential(2)} converged ${r.converged} rhs ${s2.rhsCalls} ${((performance.now() - t0) / 1000).toFixed(0)}s`);
{
  let Nt = 0, Qt = 0, worst = 0;
  legs.forEach((l, k) => { const d = s2.diagnostics(k); Nt += d.targetFlux * spec.dr; Qt += (d.balance.target + d.balance.flowWork) * spec.dr; worst = Math.max(worst, Math.abs(d.balance.residual) / (Math.abs(d.balance.in) + Math.abs(d.balance.external))); });
  const b = s2.budget();
  console.log(`target particles ${(Nt / (spec.Gin * spec.dr)).toFixed(5)} of input, power (sheath + kinetic) ${(Qt / (spec.qin * spec.dr)).toFixed(5)}; worst tube energy residual ${worst.toExponential(1)}; exchange imbalance ${b.imbalance.particles.toExponential(1)} / ${b.imbalance.energy.toExponential(1)}`);
}
void r;
// Radial profiles at the midplane (s=0 cell) and at the target, and the target heat/particle flux per tube.
const rows = legs.map((l, i) => {
  const P = l.profile(), d = s2.diagnostics(i), N = l.n;
  return { r: (i + 0.5) * spec.dr, nu: P.n[0], Teu: P.T[0], Tiu: P.Ti[0], nt: P.n[N - 1], Tet: P.T[N - 1], Tit: P.Ti[N - 1], Gt: d.targetFlux, qt: d.balance.target, s: Array.from(P.s), n: Array.from(P.n), Te: Array.from(P.T), Ti: Array.from(P.Ti), v: Array.from(P.v) };
});
writeFileSync(out, JSON.stringify({ spec, cells, KZ, rows }));
console.log(`r(mm)  n_u(1e19) Te_u  Ti_u | n_t(1e19) Te_t  Ti_t | Gamma_t(1e23) q_t(MW/m2)`);
for (const w of rows) console.log(`${(w.r * 1e3).toFixed(2).padStart(5)}  ${(w.nu / 1e19).toFixed(3)}  ${w.Teu.toFixed(1)}  ${w.Tiu.toFixed(1)} | ${(w.nt / 1e19).toFixed(3)}  ${w.Tet.toFixed(2)}  ${w.Tit.toFixed(2)} | ${(w.Gt / 1e23).toFixed(3)}  ${(w.qt / 1e6).toFixed(3)}`);
console.log(`wrote ${out}`);
