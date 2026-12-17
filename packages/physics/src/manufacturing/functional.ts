// Shared load cases on a heterogeneous voxel part. Process independent: the field may come from any
// manufacturing backend. Boundary conditions are stated in part coordinates (metres), so every
// candidate program is asked the same question.

import { solveVoxels, type VoxelProblem, type VoxelSolution } from "../solid/voxel.js";

export interface Field { nx: number; ny: number; nz: number; h: number; /** default h */ hz?: number; origin: readonly [number, number, number]; mat: Int32Array; palette: readonly Float64Array[] }
export interface Box { min: readonly [number, number, number]; max: readonly [number, number, number] }
export interface LoadCase {
  /** Prescribed displacement on nodes of filled voxels inside the box; null leaves a component free. */
  hold: { box: Box; u: readonly [number | null, number | null, number | null] }[];
  /** Total force, shared equally by the filled nodes in the box. */
  push?: { box: Box; force: readonly [number, number, number] }[];
}

export interface Response extends VoxelSolution { /** total reaction on each hold */ reactions: [number, number, number][]; nodesIn(box: Box): number[]; /** mean displacement of each pushed set */ pushed: [number, number, number][] }

export interface Posed { problem: VoxelProblem; nodesIn(box: Box): number[]; respond(s: VoxelSolution): Response }

export const solveLoad = (f: Field, lc: LoadCase, opts: { tol?: number; maxIter?: number } = {}): Response => { const p = poseLoad(f, lc); return p.respond(solveVoxels(p.problem, opts)); };

/** The load case as a problem any voxel solver can take. */
export function poseLoad(f: Field, lc: LoadCase): Posed {
  const { nx, ny, nz, h, origin: O } = f, mx = nx + 1, my = ny + 1, nn = mx * my * (nz + 1), hz = f.hz ?? h;
  const used = new Uint8Array(nn);
  for (let c = 0; c < f.mat.length; c++) if (f.mat[c]! >= 0) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    for (let a = 0; a < 8; a++) used[i + (a & 1) + mx * (j + ((a >> 1) & 1) + my * (k + (a >> 2)))] = 1;
  }
  const eps = 1e-6 * h;
  const nodesIn = (b: Box): number[] => {
    const out: number[] = [];
    for (let n = 0; n < nn; n++) if (used[n]) {
      const x = [O[0] + h * (n % mx), O[1] + h * (Math.floor(n / mx) % my), O[2] + hz * Math.floor(n / (mx * my))];
      if (x.every((v, d) => v >= b.min[d]! - eps && v <= b.max[d]! + eps)) out.push(n);
    }
    return out;
  };
  const fixed = new Float64Array(3 * nn).fill(NaN), force = new Float64Array(3 * nn);
  const held = lc.hold.map((q) => {
    const ns = nodesIn(q.box);
    if (!ns.length) throw new Error("this part has no material where the load case holds it");
    for (const n of ns) q.u.forEach((v, d) => { if (v !== null) fixed[3 * n + d] = v; });
    return ns;
  });
  const pushed = (lc.push ?? []).map((q) => {
    const ns = nodesIn(q.box);
    if (!ns.length) throw new Error("this part has no material where the load case pushes it");
    for (const n of ns) q.force.forEach((v, d) => { force[3 * n + d] += v / ns.length; });
    return ns;
  });
  const respond = (s: VoxelSolution): Response => ({
    ...s, nodesIn,
    reactions: held.map((ns) => { const r: [number, number, number] = [0, 0, 0]; for (const n of ns) for (let d = 0; d < 3; d++) r[d]! += s.reaction[3 * n + d]!; return r; }),
    pushed: pushed.map((ns) => { const r: [number, number, number] = [0, 0, 0]; for (const n of ns) for (let d = 0; d < 3; d++) r[d]! += s.u[3 * n + d]! / ns.length; return r; }),
  });
  return { problem: { nx, ny, nz, h, hz, mat: f.mat, palette: f.palette as Float64Array[], fixed, force }, nodesIn, respond };
}
