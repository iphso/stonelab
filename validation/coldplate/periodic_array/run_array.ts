// Stokes flow across a square array of circular cylinders on one periodic unit cell (periodic in x and
// y, driven at a fixed mass flow): the drag per cylinder F = G L^2 (G the mean pressure gradient, the
// solver's gradP) against Drummond & Tahir (1984, Int. J. Multiphase Flow 10:515) for the square array,
//   K / a^2 = (-ln c - 1.476 + 2 c - 1.774 c^2 + 4.076 c^3) / (8 c),   F / (mu U) = L^2 / K,
// U the superficial velocity, c = pi a^2 / L^2 (the Sangani & Acrivos 1982 square-array series in
// permeability form; within ~1% of their numerical values for c <= 0.4).
// `corner` puts the cylinder on the cell corners (four quarters cut by the periodic sides) instead of
// the centre: the same array, so the same drag, which checks the wrap links through solid and cut faces.
// Usage: npx vite-node run_array.ts [c,...] [n per L,...]   MODES=stair,apert   PLACE=centre,corner
import { cutCellApertures, cylinderMesh, voxelizeMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";

const cs = (process.argv[2] ?? "0.1,0.3").split(",").map(Number);
const ns = (process.argv[3] ?? "32,64").split(",").map(Number);
const modes = (process.env.MODES ?? "stair,apert").split(",");
const places = (process.env.PLACE ?? "centre,corner").split(",");
const L = 1, mu = 1, rho = 1e-4, U = 1;
for (const c of cs) for (const n of ns) for (const place of places) for (const mode of modes) {
  const a = Math.sqrt((c * L * L) / Math.PI), h = L / n;
  const grid = new Grid3(uniformFaces(0, L, n), uniformFaces(0, L, n), uniformFaces(0, h, 1));
  const centres = place === "centre" ? [[0.5, 0.5]] : [[0, 0], [L, 0], [0, L], [L, L]];
  const meshes = centres.map(([x, y]) => cylinderMesh(2, -1, 1, x!, y!, a, 2048));
  let fluid: Uint8Array;
  let ap: ReturnType<typeof cutCellApertures> | undefined;
  if (mode === "apert") { ap = cutCellApertures(grid, () => true, meshes, 1); fluid = ap.fluid; }
  else {
    fluid = new Uint8Array(grid.n).fill(1);
    for (const m of meshes) { const ins = voxelizeMesh(grid, m, 1).inside; for (let q = 0; q < grid.n; q++) if (ins[q]) fluid[q] = 0; }
  }
  const flow = new FlowSolver({
    grid, fluid, rho, mu, apert: ap?.apert, vfrac: ap?.vfrac,
    boundaries: [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
    periodic: [true, true, false],
    drive: { axis: 0, massFlow: rho * U * L * h },
  });
  const t0 = performance.now();
  const r = flow.solve({ tol: 1e-9, maxOuter: 20000 });
  const Fn = (flow.gradP * L * L) / (mu * U);
  const Kref = ((-Math.log(c) - 1.476 + 2 * c - 1.774 * c * c + 4.076 * c ** 3) / (8 * c)) * a * a;
  const Fref = (L * L) / Kref;
  console.log(JSON.stringify({ c, n, aOverH: a / h, place, mode, converged: r.converged, outer: r.outer, F: +Fn.toFixed(4), Fref: +Fref.toFixed(4), err: +((Fn / Fref - 1) * 100).toFixed(2), s: +((performance.now() - t0) / 1000).toFixed(1) }));
}
