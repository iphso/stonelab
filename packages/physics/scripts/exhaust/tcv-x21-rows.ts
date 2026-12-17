// TCV-X21 observables from edge-sol2d (EdgeSimulation) outputs, for scoring against the TCV-X21 dataset.
//   npx tsx scripts/exhaust/tcv-x21-rows.ts run.json [more.json ...]   writes run.rows.json next to each
// Per tube, at the radius r (cm) of its outboard-midplane depth (the dataset's r - r_sep coordinate):
//   LFS target: T_e, n_e and j_sat = e Gamma_t (the sheath-face ion flux of the solved state); LP density as the
//   dataset infers it, n_LP = j_sat / (e c_s(T_e, T_i = T_e)); IR q_par = P_band / A_band,omp * B_t / B_u (everything the
//   tube deposits, as the ledger books it). Upstream (FHRP): n_e, T_e of the first cell (the outboard midplane).
// Runs whose own ledger says not converged are skipped unless ALLOW_UNCONVERGED=1.
import { readFileSync, writeFileSync } from "node:fs";
import { HydrogenRates } from "../../src/atomic";
import { TubeFan } from "../../src/edge/fan";
import { Leg1D } from "../../src/edge/leg1d";
import { machinePath, TCV_X21 } from "../../src/edge/machine";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";

const E = 1.602176634e-19, AMU = 1.66053907e-27;
const H = new HydrogenRates(JSON.parse(readFileSync("test/plasma/fixtures/rates_deuterium.json", "utf8")));
for (const f of process.argv.slice(2)) {
  const r = JSON.parse(readFileSync(f, "utf8")), e = r.env;
  if (!r.converged && process.env.ALLOW_UNCONVERGED !== "1") { console.log(`${f}: NOT CONVERGED -- skipped`); continue; }
  const g = parseGeqdsk(readFileSync(e.geqdsk, "utf8"));
  const w = JSON.parse(readFileSync(machinePath(TCV_X21.wallFile!), "utf8"));
  g.rlim = Float64Array.from(w.r_points); g.zlim = Float64Array.from(w.z_points);
  const eq = Equilibrium.fromGeqdsk(g);
  const fan = new TubeFan(eq, e.depthsMm.map((x: number) => x * 1e-3), { direction: e.dir, matching: e.phiX === false ? "poloidal" : "x-point", baffleTubes: !!e.baffleTubes });
  const mi = e.amu * AMU;
  const rows = fan.tubes.map((t, k) => {
    const leg = new Leg1D({ length: t.length, nCells: e.cells, area: t.area, qUpstream: 0, nUpstream: 1e20, hydrogen: H, ionMass: e.amu, sheathFlux: e.sheath ?? "consistent",
      ...(e.twoT ? { twoTemperature: true, sheathModel: "kinetic" as const } : {}) });
    leg.setFaces(Float64Array.from(r.state[k].sf)); leg.u.set(r.state[k].u);
    const d = leg.diagnostics(), P = leg.profile(), n = t.tube.B.length, row = r.rows[k];
    const jsat = E * Math.abs(d.targetFlux);
    return { rcm: t.depth * 100, L: t.length, onTarget: fan.endsOnTarget[k], Tt: d.targetTemp, Tit: d.targetIonTemp, nt: d.targetDensity, jsat,
      nLP: jsat / (E * Math.sqrt((2 * E * d.targetTemp) / mi)), qt: (row.Pt / fan.bandArea[k]) * (t.tube.B[n - 1] / t.tube.B[0]), qtSheath: d.targetHeatFlux,
      nu: P.n[0], Tu: P.T[0], Tiu: P.Ti?.[0] };
  });
  const o = f.replace(/\.json$/, ".rows.json");
  writeFileSync(o, JSON.stringify({ run: f, env: e, converged: r.converged, rows }, null, 1));
  console.log(`${f} -> ${o}`);
  for (const x of rows) console.log(`  r ${x.rcm.toFixed(2)} cm L ${x.L.toFixed(1)} | up n ${x.nu.toExponential(2)} Te ${x.Tu.toFixed(1)} | tgt Te ${x.Tt.toFixed(1)} Ti ${x.Tit.toFixed(1)} n ${x.nt.toExponential(2)} nLP ${x.nLP.toExponential(2)} jsat ${(x.jsat / 1e3).toFixed(2)} kA/m2 q ${(x.qt / 1e6).toFixed(2)} (sheath ${(x.qtSheath / 1e6).toFixed(2)}) MW/m2`);
}
