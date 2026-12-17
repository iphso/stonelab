// Curved walls: laminar round pipe (D 1, Re 10, Pr 10, 20 D long) in a square conducting block, its
// wall from a 1024-sided cylinder mesh voxelised onto a Cartesian grid, with stair-stepped or cut-cell
// walls (geometry.ts cutCellWalls -> FlowProblem / ConductionProblem wallDist), at two alignments of
// the grid against the pipe. Developed Fanning f Re against 16 (Hagen-Poiseuille) and Nu_T (outer
// block at fixed T, block conducting across but not along the pipe: isothermal wall) against 3.657.
// The inlet carries exactly U pi R^2 over the voxelised inlet area. CPU f64 solvers (the GPU flow
// solver reproduces them: test/coldplate/gpu/cutcell.test.ts).
// MODES (default stair,walls): stair = whole cells; walls = cut-cell wall distances; apert = cut-cell
// apertures for the flow (cutCellApertures: partial face areas and cells; the conduction keeps the
// cut-cell wall distances, the cells their material by centre).
// Usage: npx vite-node run_pipe.ts [D/h,...]   (default 8,16,32; ~5 min)
import { cutCellApertures, cutCellWalls, cylinderMesh, voxelizeMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { assembleEnergy, solveEnergy } from "../../../packages/physics/src/coldplate/energy";

const D = 1, R = 0.5, L = 20, rho = 1, mu = 0.1, U = 1, cp = 1, kf = 0.01;
for (const m of (process.argv[2] ?? "8,16,32").split(",").map(Number))
  for (const off of [0, 0.37])
    for (const mode of (process.env.MODES ?? "stair,walls").split(",")) {
      const cut = mode !== "stair";
      const t0 = performance.now();
      const h = D / m, e = R + 2 * h;
      const cr = uniformFaces(-e - off * h, e + (1 - off) * h, Math.round((2 * e + h) / h));
      const grid = new Grid3(uniformFaces(0, L, 80), cr, cr);
      const mesh = cylinderMesh(0, -1, L + 1, 0, 0, R, 1024);
      const { inside } = voxelizeMesh(grid, mesh, 1);
      const wd = cut ? cutCellWalls(grid, (c) => inside[c] === 1, [mesh], 1).wallDist : undefined;
      const ap = mode === "apert" ? cutCellApertures(grid, () => true, [mesh], 1, Number(process.env.SUB ?? 8), Number(process.env.MINF ?? 0.02), true) : undefined;
      const fluid = ap ? ap.fluid : inside;
      const A0 = (f: number) => (ap ? ap.apert[0][f]! : 1);
      const mat = Uint8Array.from(inside, (v) => (v ? 0 : 1));
      const flow = new FlowSolver({ grid, fluid, rho, mu, boundaries: [{ name: "in", side: "x-", kind: "inlet", velocity: 0 }, { name: "out", side: "x+", kind: "outlet", p: 0 }], wallDist: wd, apert: ap?.apert, vfrac: ap?.vfrac });
      let Ain = 0;
      for (let k = 0; k < grid.nz; k++) for (let j = 0; j < grid.ny; j++) if (fluid[grid.idx(0, j, k)]) Ain += grid.dy[j]! * grid.dz[k]! * A0((grid.nx + 1) * (j + grid.ny * k));
      const uin = (U * Math.PI * R * R) / Ain;
      for (let k = 0; k < grid.nz; k++)
        for (let j = 0; j < grid.ny; j++)
          if (fluid[grid.idx(0, j, k)]) { const f = (grid.nx + 1) * (j + grid.ny * k); flow.fixed[0]![f] = uin; flow.vel[0]![f] = uin; }
      const fr = flow.solve({ tol: 1e-9, maxOuter: 4000 });
      const pAt = (i: number) => {
        let s = 0, A = 0;
        for (let k = 0; k < grid.nz; k++) for (let j = 0; j < grid.ny; j++) { const c = grid.idx(i, j, k); const v = ap ? ap.vfrac[c]! * ap.fluid[c]! : inside[c]!; if (v > 0) { s += flow.p[c]! * grid.dy[j]! * grid.dz[k]! * v; A += grid.dy[j]! * grid.dz[k]! * v; } }
        return s / A;
      };
      const dpdx = (pAt(30) - pAt(60)) / (grid.xc[60]! - grid.xc[30]!);
      const fRe = ((dpdx * D) / (2 * rho * U * U)) * ((rho * U * D) / mu);
      const walls = ["y-", "y+", "z-", "z+"] as const;
      const op = assembleEnergy({
        conduction: { grid, mat, materials: [{ name: "fluid", k: kf }, { name: "block", k: [1e-9, 1e3, 1e3] }], boundaries: walls.map((side) => ({ name: side, side, kind: "temperature" as const, T: 1 })), wallDist: wd },
        flow, cp, Tin: 0,
      });
      const T = solveEnergy(op, { scheme: "vanleer" }).T;
      // Nu_T at x/D 16: wall heat per unit length over pi D, against the mixed-mean temperature.
      const i = 64;
      let num = 0, den = 0, Q = 0;
      for (let k = 0; k < grid.nz; k++)
        for (let j = 0; j < grid.ny; j++) {
          const c = grid.idx(i, j, k);
          if (!fluid[c]) continue;
          // Mixed mean over every cell carrying flow (with apertures, also the cut cells whose centre is
          // in the block), weighted by the face mass fluxes.
          const f0 = i + (grid.nx + 1) * (j + grid.ny * k);
          const uc = 0.5 * (flow.vel[0]![f0]! * A0(f0) + flow.vel[0]![f0 + 1]! * A0(f0 + 1));
          num += uc * T[c]! * grid.dy[j]! * grid.dz[k]!;
          den += uc * grid.dy[j]! * grid.dz[k]!;
        }
      for (let f = 0; f < op.cond.bCell.length; f++) { const c = op.cond.bCell[f]!; if (c % grid.nx === i) Q += op.cond.bG[f]! * (op.cond.bT[f]! - T[c]!); }
      const Nu = ((Q / (Math.PI * D * grid.dx[i]!)) * D) / (kf * (1 - num / den));
      console.log(`D/h ${m} offset ${off.toFixed(2)} ${mode.padEnd(6)}: fRe ${fRe.toFixed(3)} (${((fRe / 16 - 1) * 100).toFixed(2)}%), Nu_T ${Nu.toFixed(3)} (${((Nu / 3.657 - 1) * 100).toFixed(2)}%); flow converged ${fr.converged}; ${grid.n} cells, ${((performance.now() - t0) / 1e3).toFixed(1)} s`);
    }
process.exit(0);
