// Strike points vs distance into the SOL (mapped to the outboard midplane).
import { readFileSync } from "node:fs";
import { parseGeqdsk, Equilibrium, fluxTube } from "../../src/magnetics";
const g = parseGeqdsk(readFileSync(process.argv[2]!, "utf8"));
const eq = Equilibrium.fromGeqdsk(g);
const xs = eq.xPoints();
console.log("X-points", xs.map(x => `(${x.R.toFixed(3)},${x.Z.toFixed(3)}) psiN=${x.psiN.toFixed(5)}`).join(" "));
const Rsep = eq.midplaneR();
const f = eq.field(Rsep, eq.axis.Z);
console.log(`Rsep=${Rsep.toFixed(4)} Bp_u=${f.Bp.toFixed(3)} Bt_u=${f.Bt.toFixed(3)}`);
const sec = xs.find(x => x.Z < -3);
if (sec) console.log(`secondary X: psiN=${sec.psiN.toFixed(5)} (${sec.psiN < 1 ? "private-flux side" : `${((eq.midplaneR(sec.psiN) - Rsep) * 1e3).toFixed(3)} mm into the SOL`})`);
else console.log("no secondary X-point inside the wall");
for (const mm of [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2, 3, 5]) {
  const tr = eq.trace(Rsep + mm * 1e-3, eq.axis.Z, { direction: -1 });
  const t = fluxTube(eq, tr, xs);
  const n = tr.L.length;
  const xp = t.xPoints.filter(x => x.distance < 0.3).map(x => `${x.L.toFixed(1)}`).join("/");
  console.log(`${mm.toFixed(1).padStart(4)} mm: L=${t.length.toFixed(1).padStart(6)} strike (${tr.R[n-1].toFixed(3)},${tr.Z[n-1].toFixed(3)}) inc=${(tr.incidence!*180/Math.PI).toFixed(2)}deg  B_u/B_t=${(t.B[0]/t.B[n-1]).toFixed(3)}  Lx=${xp}`);
}
