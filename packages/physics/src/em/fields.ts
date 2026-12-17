// Yee fields at cell centres, for drawing them (arrows, glyphs) and for energy flow: E from the
// cell's 4 edges per component, H from its 2 faces per component (yee.ts layout), and the
// Poynting vector S = E x H there. H is half a step from E in time; for drawing that is nothing.
import type { Dims } from "../grid/grid.js";

export interface CellFields {
  /** 3 floats per cell (x, y, z), cell = i + nx (j + ny k) */
  e: Float32Array;
  h: Float32Array;
  s: Float32Array;
}

export function cellFields(dims: Dims, e: ArrayLike<number>, h: ArrayLike<number>): CellFields {
  const [nx, ny, nz] = dims;
  const N = (i: number, j: number, k: number) => (i + (nx + 1) * (j + (ny + 1) * k)) * 4;
  const cells = nx * ny * nz;
  const out: CellFields = { e: new Float32Array(cells * 3), h: new Float32Array(cells * 3), s: new Float32Array(cells * 3) };
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = (i + nx * (j + ny * k)) * 3;
    const ex = (e[N(i, j, k)]! + e[N(i, j + 1, k)]! + e[N(i, j, k + 1)]! + e[N(i, j + 1, k + 1)]!) / 4;
    const ey = (e[N(i, j, k) + 1]! + e[N(i + 1, j, k) + 1]! + e[N(i, j, k + 1) + 1]! + e[N(i + 1, j, k + 1) + 1]!) / 4;
    const ez = (e[N(i, j, k) + 2]! + e[N(i + 1, j, k) + 2]! + e[N(i, j + 1, k) + 2]! + e[N(i + 1, j + 1, k) + 2]!) / 4;
    const hx = (h[N(i, j, k)]! + h[N(i + 1, j, k)]!) / 2;
    const hy = (h[N(i, j, k) + 1]! + h[N(i, j + 1, k) + 1]!) / 2;
    const hz = (h[N(i, j, k) + 2]! + h[N(i, j, k + 1) + 2]!) / 2;
    out.e.set([ex, ey, ez], c);
    out.h.set([hx, hy, hz], c);
    out.s.set([ey * hz - ez * hy, ez * hx - ex * hz, ex * hy - ey * hx], c);
  }
  return out;
}
