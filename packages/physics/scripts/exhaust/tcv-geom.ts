// TCV-X21 geometry check: our gEQDSK parser + tracer on TCV shot 65402 (t = 1.0 s).
import { readFileSync } from "node:fs";
import { buildSolTubes, machinePath } from "../../src/edge";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
// The TCV-X21 dataset: TCVX21_DATA, else $STONELAB_DATA/tcvx21 (scripts/fetch-data.sh).
const W = process.env.TCVX21_DATA ?? machinePath("$STONELAB_DATA/tcvx21");
const g = parseGeqdsk(readFileSync(`${W}/65402_t1.eqdsk`, "utf8"));
// TCV-X21's reference wall (divertor polygon without baffles) instead of the file's limiter.
const poly = JSON.parse(readFileSync(`${W}/divertor_polygon.json`, "utf8"));
g.rlim = Float64Array.from(poly.r_points);
g.zlim = Float64Array.from(poly.z_points);
const eq = Equilibrium.fromGeqdsk(g);
console.log("axis", eq.axis, "Rsep_omp", eq.midplaneR().toFixed(4), "X-points", eq.xPoints().map((x) => `(${x.R.toFixed(3)}, ${x.Z.toFixed(3)})`).join(" "));
for (const dir of [1, -1] as const) {
  const tubes = buildSolTubes(eq, [0.002, 0.005, 0.01, 0.02, 0.03, 0.04], dir);
  for (const t of tubes) console.log(`dir ${dir} r=${(t.depth * 1e3).toFixed(0)}mm L=${t.length.toFixed(2)} strike (${t.strike.R.toFixed(3)}, ${t.strike.Z.toFixed(3)}) xL=${t.xPointL.map((x) => x.toFixed(2))} Bu/Bt=${(1 / t.area(t.length)).toFixed(3)}`);
}
