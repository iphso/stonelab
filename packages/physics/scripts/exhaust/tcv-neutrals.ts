// TCV-X21 with 2-D neutrals: the same flux tubes and upstream conditions as tcv-x21.ts (q from the
// closed-tube T-matched run), but neutrals solved on the poloidal plane inside the real TCV wall
// instead of per tube. Open-divertor neutral escape is then a result of the geometry, not a width.
//   npx tsx scripts/exhaust/tcv-neutrals.ts <forward|reversed> <closed-run.json> <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates, MolecularRates } from "../../src/atomic";
import { Leg1D, buildSolTubes, machinePath } from "../../src/edge";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
import { atLength } from "../../src/magnetics/fluxtube";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D, TubeNeutralCoupling, type CoupledTube } from "../../src/neutrals";
import { goldstonKappaZ } from "../../src/plasma/formulary";

const [field = "forward", closedPath, outPath = "tcv-neutrals.json"] = process.argv.slice(2);
// The TCV-X21 dataset: TCVX21_DATA, else $STONELAB_DATA/tcvx21 (scripts/fetch-data.sh).
const W = process.env.TCVX21_DATA ?? machinePath("$STONELAB_DATA/tcvx21");
const g = parseGeqdsk(readFileSync(`${W}/65402_t1.eqdsk`, "utf8"));
const poly = JSON.parse(readFileSync(`${W}/divertor_polygon.json`, "utf8"));
g.rlim = Float64Array.from(poly.r_points); g.zlim = Float64Array.from(poly.z_points);
const eq = Equilibrium.fromGeqdsk(g);
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
const closed = JSON.parse(readFileSync(closedPath!, "utf8")).rows as { rcm: number; nu: number; qUp: number; Tu: number }[];
const depthsCm = closed.map((r) => r.rcm);
const tubes = buildSolTubes(eq, depthsCm.map((x) => x / 100), 1);
const Rsep = eq.midplaneR(), Zax = eq.axis.Z;
const edges = depthsCm.map((d, k) => [k === 0 ? d / 2 : (d + depthsCm[k - 1]) / 2, k === depthsCm.length - 1 ? d + (d - depthsCm[k - 1]) / 2 : (d + depthsCm[k + 1]) / 2]);
const kappaZ = goldstonKappaZ(1.5);
const coupled: CoupledTube[] = tubes.map((t, k) => {
  const R = Rsep + t.depth, f = eq.field(R, Zax);
  const dPsi = R * f.Bp * ((edges[k][1] - edges[k][0]) / 100);
  const leg = new Leg1D({ length: t.length, area: t.area, nCells: 120, gridPacking: 0.6, qUpstream: closed[k].qUp, nUpstream: closed[k].nu, hydrogen: H, ionMass: 2, recycling: 0.99, sheathGamma: 7, neutralTemp: 3, kappaZ, ...(process.env.TWOT !== "0" ? { twoTemperature: true, sheathModel: "kinetic" as const, ionHeatFraction: Number(process.env.FI ?? 0.3) } : {}) });
  leg.solveAdaptive({ dt0: 1e-9, maxSteps: 20000, cycles: 3 });
  return { leg, dPsi, path: (s: number) => ({ R: atLength(t.tube, t.tube.R, s), Z: atLength(t.tube, t.tube.Z, s) }), B: (s: number) => atLength(t.tube, t.tube.B, s) };
});
const rs = Array.from(poly.r_points as number[]), zs = Array.from(poly.z_points as number[]);
const res = Number(process.env.RES ?? 0.01);
const R0 = Math.min(...rs) - res, R1 = Math.max(...rs) + res, Z0 = Math.min(...zs) - res, Z1 = Math.max(...zs) + res;
const grid = new NeutralGrid2D({ R0, R1, Z0, Z1, nR: Math.round((R1 - R0) / res), nZ: Math.round((Z1 - Z0) / res), wall: polygon(rs, zs) });
console.log(`TCV ${field}: ${coupled.length} tubes; neutral grid ${grid.nR}x${grid.nZ} (${grid.nUnknown} cells in the vessel)`);
const albedo = Number(process.env.ALBEDO ?? 1);
// Core fuelling: inside the separatrix (above the X-point) neutrals are ionised by the confined
// plasma, taken at the separatrix density and 50 eV.
const xs = eq.xPoints().filter((x) => x.Z < Zax).sort((a, b) => b.Z - a.Z)[0];
const nsep = closed[0].nu, kCore = nsep * H.ionisation.at(50, nsep);
const coreLoss = (R: number, Z: number) => (Z > (xs?.Z ?? -1e9) && eq.psiN(R, Z) < 1 ? kCore : 0);
console.log(`core loss: k = ${kCore.toExponential(2)} /s inside the LCFS above Z = ${xs?.Z.toFixed(3)}`);
// MOL=1: D2 molecules (AMJUEL reduced model); FMOL: recycled fraction as D2; WREC: wall recombination.
const molecules = process.env.MOL === "1" ? { rates: new MolecularRates(JSON.parse(readFileSync("test/plasma/fixtures/amjuel_h2.json", "utf8"))), fraction: Number(process.env.FMOL ?? 1), wallRecombination: Number(process.env.WREC ?? 1) } : undefined;
const cpl = new TubeNeutralCoupling(grid, coupled, { neutralTemp: 3, lambdaMax: Number(process.env.LMAX ?? 0.1), relax: 0.5, albedo: () => albedo, backgroundLoss: coreLoss, molecules });
for (let it = 0; it < Number(process.env.ITER ?? 25); it++) {
  // MATCH=1: keep the upstream T_e at the FHRP value (the closed-tube calibration) by nudging q with
  // the conduction scaling q ~ T_u^3.5 (damped), converging together with the neutrals.
  const r = cpl.step((t) => {
    t.leg.solve({ dt0: 1e-6, maxSteps: 20000 });
    if (process.env.MATCH === "1") {
      const k = coupled.indexOf(t), Tu = t.leg.diagnostics().upstreamTemp;
      t.leg.p.qUpstream *= Math.pow(closed[k].Tu / Tu, 3.5 * 0.7);
      t.leg.solve({ dt0: 1e-6, maxSteps: 20000 });
    }
  });
  const tf = r.targetFluxes.reduce((a, b) => a + b, 0);
  const tuErr = Math.max(...coupled.map((t, k) => Math.abs(t.leg.diagnostics().upstreamTemp / closed[k].Tu - 1)));
  console.log(`it ${r.iteration}: Tu err ${(tuErr * 100).toFixed(2)}% change ${r.change.toExponential(2)} | per rad: target ${tf.toExponential(3)} recycled ${r.recycled.toExponential(3)} recombined ${r.recombined.toExponential(2)} ionised(2D) ${r.ionised2D.toExponential(3)} ionised(tubes) ${r.ionisedTubes.toExponential(3)} wall ${r.wall.toExponential(2)} | 2D residual ${r.neutral.balance.residual.toExponential(1)}${r.molecules ? ` | D2 target ${r.molecules.fromTarget.toExponential(2)} wall ${r.molecules.fromWall.toExponential(2)} destroyed ${r.molecules.destroyed.toExponential(2)} pumped ${r.molecules.pumped.toExponential(2)}` : ""}`);
  if (r.iteration >= 3 && r.change < 1e-3 && (process.env.MATCH !== "1" || tuErr < 0.005)) break;
}
const rows = coupled.map((t, k) => { const d = t.leg.diagnostics(); return { rcm: depthsCm[k], L: t.leg.p.length, nu: closed[k].nu, Tu: closed[k].nu ? d.upstreamTemp : 0, qUp: t.leg.p.qUpstream, Tt: d.targetTemp, nt: d.targetDensity, jsat: 1.602e-19 * d.targetFlux, qt: d.targetHeatFlux, Tu_model: d.upstreamTemp }; });
rows.forEach((r) => console.log(`  r=${r.rcm}cm Tt=${r.Tt.toFixed(2)} nt=${r.nt.toExponential(2)} jsat=${(r.jsat / 1e3).toFixed(1)}kA qt=${(r.qt / 1e6).toFixed(2)}MW Tu=${r.Tu_model.toFixed(1)}`));
writeFileSync(outPath, JSON.stringify({ field, rows }));
