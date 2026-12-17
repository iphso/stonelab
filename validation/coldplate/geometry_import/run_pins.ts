// Curved walls in cross flow: creeping flow across a square array of circular pins (2-D, nz 1),
// stair-stepped against cut-cell walls (geometry.ts cutCellWalls -> FlowProblem wallDist).
// One row of N pins along x between two symmetry planes at y = 0, P is the square array of pitch P.
// Uniform inflow U (the superficial velocity) at x-, fixed pressure at x+; the pressure drop per pitch
// over the middle pins gives the permeability k = mu U P / dp.
// Reference: Sangani & Acrivos (1982, Int. J. Multiphase Flow 8:193) dilute expansion for transverse
// flow through a square array, as also used by Drummond & Tahir (1984, ibid. 10:515):
//   k / a^2 = (1 / 8c) (-ln c - 1.476 + 2c - 1.774 c^2 + 4.076 c^3),   c = pi a^2 / P^2,
// truncated after c^3: at c 0.05 and 0.1 the next term is ~0.1% or less, at c 0.2 a c^4 term with a
// coefficient ~5 would be ~2% (both wall treatments converge to -1.75% there; README). The
// coefficients are as cited by later papers, not checked against the 1982 original.
// Usage: npx vite-node run_pins.ts [c,...] [ny,...]   (default 0.05,0.1,0.2 and 16,32,64)
import { cutCellWalls, cylinderMesh, mergeMeshes, voxelizeMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";

const P = 1, mu = 1, rho = 1e-4, U = 1, N = 6, lead = 1.5, tail = 1.5;
const cs = (process.argv[2] ?? "0.05,0.1,0.2").split(",").map(Number);
const nys = (process.argv[3] ?? "16,32,64").split(",").map(Number);
const ref = (c: number) => (1 / (8 * c)) * (-Math.log(c) - 1.476 + 2 * c - 1.774 * c * c + 4.076 * c ** 3);
for (const c of cs) {
  const a = Math.sqrt(c / Math.PI) * P, kRef = ref(c) * a * a;
  for (const off of [0, 0.37]) {
    for (const ny of nys) {
      const h = P / ny, Lx = lead + N * P + tail;
      const grid = new Grid3(uniformFaces(-off * h, Lx - off * h, Math.round(Lx / h)), uniformFaces(0, P, ny), uniformFaces(0, 1, 1));
      // Pin centres at x = lead + (i + 1/2) P, y = P/2; the x offset moves the grid against them.
      const mesh = mergeMeshes(Array.from({ length: N }, (_, i) => cylinderMesh(2, -1, 2, lead + (i + 0.5) * P, P / 2, a, 1024)));
      const solid = voxelizeMesh(grid, mesh, 1).inside, fluid = Uint8Array.from(solid, (v) => (v ? 0 : 1));
      for (const cut of [false, true]) {
        const t0 = performance.now();
        const wd = cut ? cutCellWalls(grid, (q) => fluid[q] === 1, [mesh], 1).wallDist : undefined;
        const flow = new FlowSolver({
          grid, fluid, rho, mu, wallDist: wd,
          boundaries: [
            { name: "in", side: "x-", kind: "inlet", velocity: U }, { name: "out", side: "x+", kind: "outlet", p: 0 },
            { name: "y-", side: "y-", kind: "symmetry" }, { name: "y+", side: "y+", kind: "symmetry" },
            { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
          ],
        });
        const fr = flow.solve({ tol: 1e-10, maxOuter: 6000 });
        // Mean pressure on the cross-section midway between pins (x = lead + i P), pins 2..N-2.
        const pAt = (x: number) => {
          let i = 0; while (grid.xc[i + 1]! < x) i++;
          const w = (x - grid.xc[i]!) / (grid.xc[i + 1]! - grid.xc[i]!);
          let s = 0, A = 0;
          for (let j = 0; j < ny; j++) { const q0 = grid.idx(i, j, 0), q1 = grid.idx(i + 1, j, 0); if (fluid[q0] && fluid[q1]) { s += ((1 - w) * flow.p[q0]! + w * flow.p[q1]!) * grid.dy[j]!; A += grid.dy[j]!; } }
          return s / A;
        };
        const dp = (pAt(lead + 2 * P) - pAt(lead + (N - 2) * P)) / (N - 4);
        const k = (mu * U * P) / dp;
        console.log(`c ${c} offset ${off.toFixed(2)} D/h ${((2 * a) / h).toFixed(1)} ${cut ? "cut cells" : "stepped  "}: k/a^2 ${(k / (a * a)).toFixed(4)} (ref ${ref(c).toFixed(4)}, ${((k / kRef - 1) * 100).toFixed(2)}%); converged ${fr.converged}; ${grid.n} cells, ${((performance.now() - t0) / 1e3).toFixed(1)} s`);
      }
    }
  }
}
process.exit(0);
