// TCV-X21 inputs for the coupled edge model: tube reach, OMP pitch, FHRP separatrix values, IR-integrated LFS power.
import { readFileSync } from "node:fs";
import { buildSolTubes, machinePath } from "../../src/edge";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
// The TCV-X21 dataset: TCVX21_DATA, else $STONELAB_DATA/tcvx21 (scripts/fetch-data.sh).
const W = process.env.TCVX21_DATA ?? machinePath("$STONELAB_DATA/tcvx21");
const g = parseGeqdsk(readFileSync(`${W}/65402_t1.eqdsk`, "utf8"));
const poly = JSON.parse(readFileSync(`${W}/divertor_polygon.json`, "utf8"));
g.rlim = Float64Array.from(poly.r_points); g.zlim = Float64Array.from(poly.z_points);
const eq = Equilibrium.fromGeqdsk(g);
const Rs = eq.midplaneR(), Zax = eq.axis.Z;
const depths = [1, 2, 3, 3.3, 3.5, 3.6, 3.7, 3.8, 3.9].map((x) => x / 100);
for (const t of buildSolTubes(eq, depths, 1)) console.log(`r ${(t.depth * 1e3).toFixed(0)} mm L ${t.length.toFixed(2)} strike (${t.strike.R.toFixed(3)}, ${t.strike.Z.toFixed(3)}) Bt/Bu ${(1 / t.area(t.length)).toFixed(3)}`);
const f0 = eq.field(Rs, Zax);
console.log(`OMP: Rsep ${Rs.toFixed(4)} Bp ${f0.Bp.toFixed(4)} B ${Math.hypot(f0.Bp, f0.Bt ?? 0).toFixed(3)}`, JSON.stringify(f0));
const data = JSON.parse(readFileSync(`${W}/tcvx21_profiles.json`, "utf8"));
for (const field of ["forward", "reversed"]) {
  const d = data[field];
  const pr = (o: any) => o.r_cm.map((r: number, i: number) => [r, o.value[i]]).filter((p: any) => p[1] !== null && Number.isFinite(p[1])).sort((a: any, b: any) => a[0] - b[0]);
  const near0 = (o: any) => { const p = pr(o); const q = p.filter((x: any) => Math.abs(x[0]) < 0.3); return q.map((x: any) => `${x[0].toFixed(2)}:${Number(x[1]).toPrecision(3)}`).join(" "); };
  console.log(field, "FHRP n near sep", near0(d.FHRP.density), "| T", near0(d.FHRP.electron_temp));
  console.log(field, "FHRP keys", Object.keys(d.FHRP), "IR keys", Object.keys(d["LFS-IR"]));
  // IR power: P = int q_par,t 2 pi R_omp (Bp/B)_omp (B_omp/B_t) dr over the IR profile (r mapped to OMP)
  const ir = pr(d["LFS-IR"].q_parallel);
  let P = 0, Pp = 0;
  const tubesAt = (rm: number) => { if (rm <= 0) return 1.35; const t = buildSolTubes(eq, [Math.min(rm, 0.036)], 1)[0]; return 1 / t.area(t.length); };
  const ratio = [0.002, 0.01, 0.02, 0.03].map((r) => [r, tubesAt(r)]);
  const rat = (r: number) => { const x = Math.max(0.002, Math.min(0.03, r)); for (let k = 1; k < ratio.length; k++) if (x <= ratio[k][0]) { const w = (x - ratio[k - 1][0]) / (ratio[k][0] - ratio[k - 1][0]); return ratio[k - 1][1] * (1 - w) + ratio[k][1] * w; } return ratio[3][1]; };
  const B = Math.hypot(f0.Bp, (f0 as any).Bt ?? (f0 as any).Bphi ?? 0);
  for (let i = 1; i < ir.length; i++) { const r0 = ir[i - 1][0] / 100, r1 = ir[i][0] / 100, q = 0.5 * (ir[i - 1][1] + ir[i][1]), rm = 0.5 * (r0 + r1); const dP = q * 2 * Math.PI * (Rs + rm) * (f0.Bp / B) / rat(rm) * (r1 - r0); P += dP; if (rm < 0) Pp += dP; }
  console.log(field, `IR r ${ir[0][0].toFixed(2)}..${ir[ir.length - 1][0].toFixed(2)} cm, peak ${(Math.max(...ir.map((x: any) => x[1])) / 1e6).toFixed(2)} MW/m2; P_LFS ${(P / 1e3).toFixed(1)} kW (r<0 part ${(Pp / 1e3).toFixed(1)} kW)`);
}
