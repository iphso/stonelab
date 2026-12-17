// Liquid particles onto the cell grid, for exports (cache-vdb.ts): a fog density, and from it a
// narrow-band level set of the surface that Houdini and Blender can mesh or render directly.
import type { Dims } from "./cache.js";

export interface ParticleGrid {
  /** xyz in metres (+ a spare float) per particle; particles with x < 0 are dead (the narrow band's mark). */
  positions: Float32Array;
  /** Particles to read (the live count: slots past it are unused). */
  live: number;
  dims: Dims;
  dx: number;
  origin: readonly [number, number, number];
  /** Particles a full cell holds at rest (the solver seeds PARTICLES_PER_CELL). */
  perCell: number;
  /** Narrow band: cells whose liquid the grid carries with no particles (u32 0/1 per cell), full. */
  interior?: Float32Array;
}

/** Liquid fraction per cell: each particle splatted trilinearly (cloud in cell) at 1/perCell, and
 * narrow-band interior cells full. About 1 inside the liquid, 0 in air, 1/2 at the surface. */
export function particleDensity(p: ParticleGrid): Float32Array {
  const [nx, ny, nz] = p.dims;
  const d = new Float32Array(nx * ny * nz);
  const m = 1 / p.perCell;
  for (let n = 0; n < p.live; n++) {
    const x = p.positions[4 * n]!;
    if (!(x >= 0)) continue;
    // cell-centre coordinates
    const g = [(x - p.origin[0]) / p.dx - 0.5, (p.positions[4 * n + 1]! - p.origin[1]) / p.dx - 0.5, (p.positions[4 * n + 2]! - p.origin[2]) / p.dx - 0.5];
    const i0 = Math.floor(g[0]!), j0 = Math.floor(g[1]!), k0 = Math.floor(g[2]!);
    const fx = g[0]! - i0, fy = g[1]! - j0, fz = g[2]! - k0;
    for (let c = 0; c < 8; c++) {
      const i = i0 + (c & 1), j = j0 + ((c >> 1) & 1), k = k0 + (c >> 2);
      if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
      d[i + nx * (j + ny * k)]! += m * (c & 1 ? fx : 1 - fx) * ((c >> 1) & 1 ? fy : 1 - fy) * (c >> 2 ? fz : 1 - fz);
    }
  }
  if (p.interior) {
    const bits = new Uint32Array(p.interior.buffer, p.interior.byteOffset, p.interior.length);
    for (let c = 0; c < d.length; c++) if (bits[c]) d[c] = Math.max(d[c]!, 1);
  }
  return d;
}

/** Signed distance (metres, negative inside) to the density's `iso` surface, within `halfWidth`
 * cells of it; beyond, -halfWidth*dx inside and +halfWidth*dx outside (a VDB narrow-band level set,
 * background +halfWidth*dx). The surface is placed between neighbouring cells by linear
 * interpolation of the density, so it is sub-cell accurate where the density is smooth. */
export function levelSet(density: Float32Array, dims: Dims, dx: number, iso = 0.5, halfWidth = 3): Float32Array {
  const [nx, ny, nz] = dims;
  const band = halfWidth * dx;
  const dist = new Float32Array(density.length).fill(band);
  const at = (i: number, j: number, k: number) => i + nx * (j + ny * k);
  const r = Math.ceil(halfWidth);
  // every crossing between face neighbours, then the distance to it stamped round it
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const a = density[at(i, j, k)]!;
    for (let axis = 0; axis < 3; axis++) {
      const i1 = i + (axis === 0 ? 1 : 0), j1 = j + (axis === 1 ? 1 : 0), k1 = k + (axis === 2 ? 1 : 0);
      if (i1 >= nx || j1 >= ny || k1 >= nz) continue;
      const b = density[at(i1, j1, k1)]!;
      if ((a >= iso) === (b >= iso)) continue;
      const t = (iso - a) / (b - a);
      const px = i + (axis === 0 ? t : 0), py = j + (axis === 1 ? t : 0), pz = k + (axis === 2 ? t : 0);
      for (let z = Math.max(0, Math.floor(pz) - r); z <= Math.min(nz - 1, Math.floor(pz) + r + 1); z++)
        for (let y = Math.max(0, Math.floor(py) - r); y <= Math.min(ny - 1, Math.floor(py) + r + 1); y++)
          for (let x = Math.max(0, Math.floor(px) - r); x <= Math.min(nx - 1, Math.floor(px) + r + 1); x++) {
            const e = Math.hypot(x - px, y - py, z - pz) * dx;
            const c = at(x, y, z);
            if (e < dist[c]!) dist[c] = e;
          }
    }
  }
  for (let c = 0; c < dist.length; c++) if (density[c]! >= iso) dist[c] = -dist[c]!;
  return dist;
}
