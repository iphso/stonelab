// Grid adequacy for bluff bodies in the coolant (pins, posts): how many cells span each rounded obstacle.
// Turbulent separation from a smooth curved wall is not pinned by a corner, so its position -- and the
// drag and pressure drop -- depend on how well the wall is resolved. Ames pin fins (rung 17) under
// linear upwind: f -30% / -22% / -11% vs experiment at D/h 16 / 24 / 32; OpenFOAM linearUpwind on
// snapped pins shows the same trend (validation/coldplate/pinfin_ames/README.md). Sharp-edged obstacles
// separate at their corners and are not counted. Laminar flow is fine coarser (Re 100 cylinder: Cd within
// 2% at D/h 16, geometry_import/README.md).

import type { Grid3 } from "./grid";

export interface BluffBodies {
  /** Rounded obstacle cross-sections found (one per plane they cross). */
  count: number;
  /** Equivalent diameter in local cells, sqrt(4 A / pi) / h: median and smallest over the cross-sections. */
  medianCells: number;
  minCells: number;
}

/** Cross-sections of obstacles in planes normal to each axis: connected (4-neighbour) non-fluid regions
 *  of a plane that do not touch its edge. Counted when compact (bounding-box aspect <= 3, so not a fin
 *  along the flow), rounded (fill of the bounding box below `roundFill`: a circle is pi / 4, a square 1),
 *  and at least `minArea` cells (voxel specks). */
export function bluffBodies(grid: Grid3, isFluid: (c: number) => boolean, minArea = 4, roundFill = 0.9): BluffBodies {
  const { nx, ny, nz } = grid;
  const n = [nx, ny, nz];
  const sizes: number[] = [];
  for (let ax = 0; ax < 3; ax++) {
    const a = (ax + 1) % 3, b = (ax + 2) % 3; // in-plane axes
    const na = n[a]!, nb = n[b]!;
    const seen = new Uint8Array(na * nb);
    const stack: number[] = [];
    for (let l = 0; l < n[ax]!; l++) {
      seen.fill(0);
      const cell = (ia: number, ib: number) => {
        const ijk = [0, 0, 0];
        ijk[ax] = l; ijk[a] = ia; ijk[b] = ib;
        return grid.idx(ijk[0]!, ijk[1]!, ijk[2]!);
      };
      for (let s0 = 0; s0 < na * nb; s0++) {
        if (seen[s0] || isFluid(cell(s0 % na, Math.floor(s0 / na)))) continue;
        let cells = 0, edge = false;
        let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
        seen[s0] = 1; stack.push(s0);
        while (stack.length) {
          const s = stack.pop()!, ia = s % na, ib = (s - ia) / na;
          cells++;
          a0 = Math.min(a0, ia); a1 = Math.max(a1, ia); b0 = Math.min(b0, ib); b1 = Math.max(b1, ib);
          if (ia === 0 || ib === 0 || ia === na - 1 || ib === nb - 1) edge = true;
          for (const [ja, jb] of [[ia - 1, ib], [ia + 1, ib], [ia, ib - 1], [ia, ib + 1]] as const) {
            if (ja < 0 || jb < 0 || ja >= na || jb >= nb) continue;
            const t = ja + na * jb;
            if (seen[t] || isFluid(cell(ja, jb))) continue;
            seen[t] = 1; stack.push(t);
          }
        }
        if (edge || cells < minArea) continue;
        const wa = a1 - a0 + 1, wb = b1 - b0 + 1;
        if (Math.max(wa, wb) > 3 * Math.min(wa, wb) || cells / (wa * wb) >= roundFill) continue;
        sizes.push(Math.sqrt((4 * cells) / Math.PI)); // in cells: sqrt(4 A / pi) / sqrt(A / cells)
      }
    }
  }
  sizes.sort((x, y) => x - y);
  return { count: sizes.length, medianCells: sizes.length ? sizes[sizes.length >> 1]! : NaN, minCells: sizes.length ? sizes[0]! : NaN };
}

/** Rounded obstacles need about this many cells across for turbulent separation (and drag) within ~10%. */
export const TURBULENT_BLUFF_CELLS = 32;
