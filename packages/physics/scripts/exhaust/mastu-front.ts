// Validation row "front-mastu-shape": front position vs upstream density for MAST-U SXD / ED / CD,
// on the outer-leg geometry traced from the open dataset's SOLPS grids (ring 21, ~0.5 mm outside
// the separatrix). Same upstream heat flux for all shapes; density is the control (as in the
// experiment's fuelling ramp); deuterium only. Writes n_u(front) with the poloidal front distance.
//   npx tsx scripts/exhaust/mastu-front.ts <SXD|ED|CD> out.json
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates, RateTable } from "../../src/atomic";
import { Leg1D, traceFront } from "../../src/edge";
const [cfg, out] = process.argv.slice(2);
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding exhaust/validation/data/mastu_geometry.json");
const G = JSON.parse(readFileSync(`${process.env.STONELAB_DATA}/exhaust/validation/data/mastu_geometry.json`, "utf8"))[cfg].flux_tube_primary_ring21;
const s: number[] = G.s_par_m, B: number[] = G.B_tot_T, Bp: number[] = G.B_pol_T, spol: number[] = G.s_pol_m;
const L: number = G.L_par_total_m, Lpol: number = G.L_pol_total_m;
const interp = (x: number[], y: number[], v: number) => { if (v <= x[0]) return y[0]; for (let k = 1; k < x.length; k++) if (v <= x[k]) { const w = (v - x[k - 1]) / (x[k] - x[k - 1]); return y[k - 1] + w * (y[k] - y[k - 1]); } return y[y.length - 1]; };
const area = (v: number) => B[0] / interp(s, B, v);
const pitchSq = (v: number) => Math.min(1e5, (interp(s, B, v) / interp(s, Bp, v)) ** 2);
// Upstream q_par: P_SOL 1.14 MW (dataset median), 1/3 to the lower outer leg, lambda_q 5 mm at the OMP.
const Psol = 1.14e6, frac = Number(process.env.FRAC ?? 1 / 3), lamq = Number(process.env.LAMQ ?? 5e-3), Romp = 1.378;
const q = (Psol * frac * (B[0] / Bp[0])) / (2 * Math.PI * Romp * lamq);
const proj = process.env.PROJ !== "0";
// Intrinsic carbon (graphite walls): fixed fraction CC of n_e, Mavrin Lz at ne_tau 5e16.
const cc = Number(process.env.CC ?? 0);
const cf = JSON.parse(readFileSync("test/plasma/fixtures/carbon_mavrin_5e16.json", "utf8"));
const carbon = new RateTable(cf.Te, [1e17, 1e22], (cf.Lz as number[]).map((z) => [z, z]));
const leg = new Leg1D({ length: L, area, nCells: 160, gridPacking: 0.8, qUpstream: q, nUpstream: 5e18, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3,
  ...(cc > 0 ? { impurity: { cooling: carbon, fraction: cc } } : {}),
  ...(proj ? { neutralDiffusionFactor: pitchSq } : {}), ...(process.env.TWOT ? { twoTemperature: true, sheathModel: "kinetic" as const } : {}) });
console.log(`${cfg}: L=${L.toFixed(2)} m, L_pol=${Lpol.toFixed(2)} m, B_omp/Bp_omp=${(B[0] / Bp[0]).toFixed(1)}, q_par,u=${(q / 1e6).toFixed(2)} MW/m2, projection=${proj}, c_C=${cc}`);
// fixed-n_u continuation up to just before onset (T_t < 6 eV)
leg.solveAdaptive({ dt0: 1e-8, maxSteps: 20000, cycles: 4 });
let nu = 5e18, fac = 1.2;
while (leg.diagnostics().targetTemp > 6 && fac > 1.001) {
  const good = Float64Array.from(leg.u), faces = Float64Array.from(leg.sf);
  (leg.p as { nUpstream: number }).nUpstream = nu * fac;
  const r = leg.solveAdaptive({ dt0: 1e-6, maxSteps: 20000, cycles: 3 });
  if (r.converged && leg.diagnostics().targetTemp > 3) { nu *= fac; console.log(`  ramp n_u=${nu.toExponential(2)} T_t=${leg.diagnostics().targetTemp.toFixed(2)}`); if (leg.diagnostics().targetTemp < 12) fac = Math.min(fac, 1.03); }
  else { leg.setFaces(faces); leg.u.set(good); (leg.p as { nUpstream: number }).nUpstream = nu; fac = Math.sqrt(fac); }
}
const sx = L - G.s_par_xpoint_m; // X-point height above target (parallel)
const polFromTarget = (h: number) => Lpol - interp(s, spol, L - h);
const tr = traceFront(leg, { control: "density", fmax: Math.min(sx * 0.98, Number(process.env.FMAX ?? 1e9)),
  onPoint: (p) => console.log(`front=${p.front.toFixed(3)} m (pol ${polFromTarget(p.front).toFixed(3)} m) n_u=${p.cz.toExponential(3)} Tt=${p.targetTemp.toFixed(2)} Tu=${p.upstreamTemp.toFixed(1)}`) });
writeFileSync(out, JSON.stringify({ cfg, L, Lpol, xpointHeight: sx, q, points: tr.points.map((p) => ({ ...p, frontPol: polFromTarget(p.front) })), reached: tr.reached, complete: tr.complete }));
console.log(`done: reached ${tr.reached.toFixed(2)} m of ${sx.toFixed(2)} m (X-point)`);
