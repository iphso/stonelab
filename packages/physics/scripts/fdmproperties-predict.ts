// Predictions for the FDMProperties coupons (hackaday.io/project/12439) from their G-code only.
// Written before any measured modulus was read. vite-node scripts/fdmproperties-predict.ts <PythonGCode dir>
// Moduli are per unit bulk modulus: one scalar is calibrated on series A, by validation/fdm/fdmproperties_score.py.
import { readFileSync, writeFileSync } from "node:fs";
import { parseGcode } from "../src/manufacturing/fdm/gcode.js";
import { plan } from "../src/manufacturing/fdm/motion.js";
import { extractBeads } from "../src/manufacturing/fdm/beads.js";
import { deposit, gridFor } from "../src/manufacturing/fdm/deposit.js";
import { massOnly, rodriguez, stiffnessField } from "../src/manufacturing/fdm/effective.js";
import { solveLoad } from "../src/manufacturing/functional.js";
import { frameAlong, invert6, rotate } from "../src/solid/voxel.js";

const NU = 0.35, dir = process.argv[2]!, out = process.argv[3]!;
// series, file, layer height (mm), raster angle to the load (y), deg
const CASES = [["A", "0degASTM", 0.4, 0], ["D", "10degASTM", 0.4, 10], ["G", "90degASTM", 0.4, 90], ["N45", "45deg", 0.36, 45], ["N60", "60deg", 0.36, 60], ["N90", "90deg", 0.36, 90]] as const;
const rows: Record<string, unknown>[] = [];
const only = process.argv[4]; // one series per process
for (const [id, file, h, ang] of CASES) {
  if (only && id !== only) continue;
  const g = parseGcode(readFileSync(`${dir}/${file}.gcode`, "utf8")), p = plan(g);
  // Generator header: 1.79 mm filament, 126.5 mm fed per 100 commanded. Methods: 210 C.
  const b = extractBeads(g, p.timed, p.duration, { filamentDiameter: 1.79, flow: 1.265, nozzleT: 210 });
  const d = deposit(b, gridFor(b, h * 1e-3), { sub: 4 });
  const { nx, ny, nz } = d.grid;
  let s = 0, m = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (i > 5 && i < nx - 6 && j > 20 && j < ny - 21) { s += d.phi[i + nx * (j + ny * k)]!; m++; }
  const rho = 1 - s / m;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < b.n; i++) for (const o of [6 * i, 6 * i + 3]) { x0 = Math.min(x0, b.p[o]!); x1 = Math.max(x1, b.p[o]!); y0 = Math.min(y0, b.p[o + 1]!); y1 = Math.max(y1, b.p[o + 1]!); }
  const off = (pr: boolean) => { const t = ((90 - ang) * Math.PI) / 180; return 1 / invert6(rotate(rodriguez(1, NU, pr)(rho), frameAlong([Math.cos(t), Math.sin(t), 0])))[7]!; };
  const fe = (lam: ReturnType<typeof rodriguez>) => {
    const f = stiffnessField(d, lam, { window: 2 }), H = f.h, Oy = f.origin[1];
    const snap = (y: number) => Oy + H * Math.round((y - Oy) / H);
    const c = (y0 + y1) / 2, jl = snap(c - 0.05), jh = snap(c + 0.05), gl = snap(c - 0.0125), gh = snap(c + 0.0125);
    // Cut the coupon at the jaws: 100 mm between clamps, strain over the central 25 mm.
    for (let q = 0; q < f.mat.length; q++) { const yc = Oy + H * ((Math.floor(q / nx) % ny) + 0.5); if (yc < jl || yc > jh) f.mat[q] = -1; }
    const box = (y: number) => ({ min: [-1, y, -1] as const, max: [1, y, 1] as const });
    const r = solveLoad(f, { hold: [{ box: box(jl), u: [0, 0, 0] }, { box: box(jh), u: [0, 1e-3 * (jh - jl), 0] }] }, { tol: 1e-5, maxIter: 8000 });
    const mean = (y: number) => { const ns = r.nodesIn(box(y)); return ns.reduce((a, n) => a + r.u[3 * n + 1]!, 0) / ns.length; };
    const area = (x1 - x0 + b.width[0]!) * nz * H; // as a caliper would read the commanded part
    return { E: r.reactions[1]![1]! / area / ((mean(gh) - mean(gl)) / (gh - gl)), it: r.iterations, res: r.relResidual };
  };
  const P = fe(rodriguez(1, NU)), Q = fe(rodriguez(1, NU, true)), M = fe(massOnly(1, NU));
  const row = { id, rho, width_mm: (x1 - x0) * 1e3, thickness_mm: nz * h, beads: b.n, overfill: d.audit.overfill / d.audit.commanded, constant: 1, massOnly: M.E, closed: off(false), closedPrinted: off(true), pipeline: P.E, pipelinePrinted: Q.E, it: [P.it, Q.it, M.it], res: [P.res, Q.res, M.res] };
  rows.push(row); console.log(JSON.stringify(row));
}
writeFileSync(out, JSON.stringify(rows, null, 1));
