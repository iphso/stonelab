// Pressure drag on a cut-cell cylinder: steady laminar flow past a circular cylinder at Re_D 20 and 40
// (separated, attached wake), 2-D (nz 1). Drag from the x-momentum balance over the domain (symmetry
// sides carry no flux or shear): F = int_in (p + rho u^2) dy - int_out (p + rho u^2) dy.
// References (unconfined cylinder): Dennis & Chang (1970, JFM 42:471) Cd 2.045 (Re 20), 1.522 (Re 40);
// Fornberg (1980, JFM 98:819) 2.000 / 1.498; Tritton's (1959) measurements ~2.05 / ~1.57. The domain
// here is 60 D across (blockage 1/60), which raises Cd by ~2-3% at these Re (Kanaris et al. confinement
// studies); the stair vs cut-cell difference and the grid trend are the point.
// Usage: npx vite-node run_cylinder.ts [Re,...] [D/h,...]   (GPU SIMPLEC; CPU=1 the f64 CPU solver)
//   MODES (default stair,walls): stair = whole cells; walls = cut-cell wall distances (wallDist);
//   apert = cut-cell apertures (cutCellApertures: partial face areas and cells).
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { cutCellApertures, cutCellWalls, cylinderMesh, voxelizeMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const Res = (process.argv[2] ?? "20,40").split(",").map(Number);
const nds = (process.argv[3] ?? "16,32").split(",").map(Number);
const D = 1, U = 1, rho = 1, L = 30;
const modes = (process.env.MODES ?? "stair,walls").split(",");
for (const Re of Res) for (const nd of nds) for (const mode of modes) {
  const cut = mode !== "stair";
  const h = D / nd, mu = (rho * U * D) / Re;
  // Uniform h over |x|, |y| < 1.5 D, stretched to +-L (downstream 2 L).
  const ax = (lo: number, hi: number) => axisFaces([
    { length: lo - 1.5, n: Math.round(12 + 4 * Math.log2(nd)), cluster: "end", beta: 2.5 },
    { length: 3, n: Math.round(3 * nd) },
    { length: hi - 1.5, n: Math.round(12 + 4 * Math.log2(nd) + (hi > lo ? 20 : 0)), cluster: "start", beta: 2.5 },
  ], -lo);
  const grid = new Grid3(ax(L, 2 * L), ax(L, L), uniformFaces(0, h, 1));
  const mesh = cylinderMesh(2, -1, 1, 0.013 * h, 0.029 * h, D / 2, 2048);
  const solid = voxelizeMesh(grid, mesh, 1).inside;
  let fluid = Uint8Array.from(solid, (v) => (v ? 0 : 1));
  const wd = mode === "walls" ? cutCellWalls(grid, (c) => fluid[c] === 1, [mesh], 1).wallDist : undefined;
  const ap = mode === "apert" ? cutCellApertures(grid, () => true, [mesh], 1) : undefined;
  if (ap) fluid = ap.fluid;
  const flow = new FlowSolver({
    grid, fluid, rho, mu, wallDist: wd, apert: ap?.apert,
    boundaries: [
      { name: "in", side: "x-", kind: "inlet", velocity: U }, { name: "out", side: "x+", kind: "outlet", p: 0 },
      { name: "y-", side: "y-", kind: "symmetry" }, { name: "y+", side: "y+", kind: "symmetry" },
      { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
    ],
  });
  const t0 = performance.now();
  let r: { outer: number; converged: boolean };
  if (process.env.CPU) r = flow.solve({ tol: 1e-8, maxOuter: 20000 });
  else {
    const gs = new GpuSimplec(device, flow, {});
    r = await gs.solve({ tol: 1e-6, maxOuter: 20000, stall: 5000 });
    await gs.download();
  }
  const { nx, ny } = grid, u = flow.vel[0]!;
  let F = 0;
  for (const [i, sgn] of [[0, 1], [nx - 1, -1]] as const) {
    for (let j = 0; j < ny; j++) {
      const c = grid.idx(i, j, 0), uf = u[(i === 0 ? 0 : nx) + (nx + 1) * j]!;
      // Boundary face pressure: the cell value (zero-gradient inlet; the outlet face is p = 0).
      const pf = i === 0 ? flow.p[c]! : 0;
      const A = ap ? ap.apert[0][(i === 0 ? 0 : nx) + (nx + 1) * j]! : 1;
      F += sgn * (pf + rho * uf * uf) * grid.dy[j]! * A;
    }
  }
  const Cd = F / (0.5 * rho * U * U * D);
  console.log(`Re ${Re} D/h ${nd} ${mode.padEnd(6)}: Cd ${Cd.toFixed(4)} (Dennis & Chang ${Re === 40 ? 1.522 : Re === 20 ? 2.045 : "-"}); ${grid.n} cells, outer ${r.outer} conv ${r.converged}, ${((performance.now() - t0) / 1e3).toFixed(1)} s`);
}
process.exit(0);
