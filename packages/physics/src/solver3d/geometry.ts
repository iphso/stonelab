// Geometry of a Solver3D run: the fluid region as a signed distance (positive in the fluid), the
// MAC grid's cell/face classification derived from it, and the pressure operator's coefficients
// on every multigrid level. All of it is computed once on the CPU (it's static) and uploaded; the
// GPU kernels evaluate the *same* SDF (`sdfWgsl`) only to place the wall between a fluid node and
// a solid neighbour (the Shortley-Weller distance), never to classify.
//
// Layout (shared with every kernel): cell (i,j,k) -> i + nx*(j + ny*k). The box's cross-section is
// centred on the tube axis. Cell centre: x = (i + 0.5 - nx/2) h, y likewise, z = (k + 0.5) hz.
// Velocity nodes live on each cell's *lower* face: u(i,j,k) at x = (i - nx/2) h, v at y = (j -
// ny/2) h, w at z = k hz. All indices wrap (periodic) on every axis; x and y never actually wrap
// because the box edge is solid.

import type { ResolvedConfig } from "./config.js";
import { buildBodies } from "./bodies.js";

/** Mask bits, one u32 per cell. */
export const MASK = {
  /** The cell is a pressure unknown (one of its six faces is open). Scalars live on these cells. */
  UNKNOWN: 1,
  /** The cell's u/v/w face node is fluid (open face). Bit for axis a: 2 << a. */
  U: 2,
  V: 4,
  W: 8,
  /** The cell centre is in the fluid. */
  CENTRE: 16,
  /** Some open node of this cell (or the cell, for scalars) has a solid axis neighbour: the wall
   * kernels' cheap pre-filter. */
  NEAR: 32,
  /** Open z: the inflow face (the lower w face of layer 0): velocity prescribed, closed for the pressure. */
  INFLOW: 64,
  /** Open z: the outlet ghost layer (k = nz - 1): p = 0 at its centre (Dirichlet), zero-gradient u/v,
   * its lower w face the outlet (convective). Not an unknown. */
  GHOST: 128,
  /** Thin walls (geometry.thinWalls): bit CUT << (3 a + b) = the link from this cell's component-a
   * node to its neighbour along +b crosses the solid, though both nodes are open. */
  CUT: 256,
} as const;

/** Whether the segment from p to p + len e_axis crosses the solid (sphere tracing a signed distance
 * that is exact or a lower bound, positive in the fluid). */
export function segmentCrosses(sdf: (x: number, y: number, z: number) => number, p: [number, number, number], axis: number, len: number): boolean {
  const eps = 1e-6 * len;
  let t = 0;
  for (let it = 0; it < 200 && t <= len; it++) {
    const s = sdf(axis === 0 ? p[0] + t : p[0], axis === 1 ? p[1] + t : p[1], axis === 2 ? p[2] + t : p[2]);
    if (s <= eps) return true;
    t += s;
  }
  return false;
}

export interface GridGeom {
  nx: number;
  ny: number;
  nz: number;
  h: number;
  hz: number;
  /** Position of the box's lower corner (node (0,0,0)). */
  origin: [number, number, number];
}

export function gridGeom(c: ResolvedConfig): GridGeom {
  const { nx, ny, nz, h, hz } = c.grid;
  return { nx, ny, nz, h, hz, origin: [-0.5 * nx * h, -0.5 * ny * h, 0] };
}

/** Signed distance to the wall, positive in the fluid (CPU mirror of `sdfWgsl`). */
export function makeSdf(c: ResolvedConfig): (x: number, y: number, z: number) => number {
  const R = c.geometry.tube.radius;
  const rod = c.geometry.rodRadius;
  const discs = c.geometry.discs;
  const lz = c.grid.periodicZ ? c.grid.nz * c.grid.hz : 1e30;
  const bodies = buildBodies(c.geometry.bodies ?? [], c.grid.periodicZ ? lz : 0).map((b, m) => b.electrode(1, `body${m}`).sdf);
  return (x, y, z) => {
    const r = Math.hypot(x, y);
    let d = R - r;
    for (const bs of bodies) d = Math.min(d, bs(x, y, z));
    if (rod > 0) d = Math.min(d, r - rod);
    if (discs.length) {
      const zw = ((z % lz) + lz) % lz;
      for (const disc of discs) {
        // Periodic image nearest to the disc centre.
        let dz = zw - disc.z;
        dz -= lz * Math.round(dz / lz);
        const ax = r - disc.radius;
        const az = Math.abs(dz) - 0.5 * disc.thickness;
        const solid = Math.min(Math.max(ax, az), 0) + Math.hypot(Math.max(ax, 0), Math.max(az, 0));
        d = Math.min(d, solid);
      }
    }
    return d;
  };
}

const f = (v: number) => {
  const s = String(v);
  return /[.eE]/.test(s) ? s : `${s}.0`;
};

/** WGSL `fn sdf(p: vec3f) -> f32` for the same geometry. */
export function sdfWgsl(c: ResolvedConfig): string {
  const R = c.geometry.tube.radius;
  const rod = c.geometry.rodRadius;
  const lz = c.grid.periodicZ ? c.grid.nz * c.grid.hz : 1e30;
  const bodies = buildBodies(c.geometry.bodies ?? [], c.grid.periodicZ ? lz : 0);
  const pre: string[] = [];
  const lines = [`fn sdf(p: vec3f) -> f32 {`, `  let r = length(p.xy);`, `  var d = ${f(R)} - r;`];
  for (const b of bodies) {
    pre.push(b.wgsl.decls);
    lines.push(`  d = min(d, ${b.wgsl.fn}(p));`);
  }
  if (rod > 0) lines.push(`  d = min(d, r - ${f(rod)});`);
  if (c.geometry.discs.length) {
    lines.push(`  let zw = p.z - ${f(lz)} * floor(p.z / ${f(lz)});`);
    for (const disc of c.geometry.discs) {
      lines.push(`  {`);
      lines.push(`    var dz = zw - ${f(disc.z)};`);
      lines.push(`    dz -= ${f(lz)} * round(dz / ${f(lz)});`);
      lines.push(`    let a = vec2f(r - ${f(disc.radius)}, abs(dz) - ${f(0.5 * disc.thickness)});`);
      lines.push(`    d = min(d, min(max(a.x, a.y), 0.0) + length(max(a, vec2f(0.0))));`);
      lines.push(`  }`);
    }
  }
  lines.push(`  return d;`, `}`);
  return [...pre, ...lines].join("\n");
}

/** Per-cell masks (see MASK). */
export function buildMask(g: GridGeom, sdf: (x: number, y: number, z: number) => number, openZ = false, consistentNodes = false, thinWalls = false): Uint32Array {
  const { nx, ny, nz, h, hz, origin } = g;
  const n = nx * ny * nz;
  const mask = new Uint32Array(n);
  for (let k = 0; k < nz; k++) {
    const zc = origin[2] + (k + 0.5) * hz;
    const zf = origin[2] + k * hz;
    for (let j = 0; j < ny; j++) {
      const yc = origin[1] + (j + 0.5) * h;
      const yf = origin[1] + j * h;
      for (let i = 0; i < nx; i++) {
        const xc = origin[0] + (i + 0.5) * h;
        const xf = origin[0] + i * h;
        let m = 0;
        if (sdf(xf, yc, zc) > 0) m |= MASK.U;
        if (sdf(xc, yf, zc) > 0) m |= MASK.V;
        if (sdf(xc, yc, zf) > 0) m |= MASK.W;
        if (thinWalls) {
          // The face between two cell centres is closed when the link between them crosses the solid.
          if (m & MASK.U && segmentCrosses(sdf, [xc - h, yc, zc], 0, h)) m &= ~MASK.U;
          if (m & MASK.V && segmentCrosses(sdf, [xc, yc - h, zc], 1, h)) m &= ~MASK.V;
          if (m & MASK.W && (!openZ || k > 0) && segmentCrosses(sdf, [xc, yc, zc - hz], 2, hz)) m &= ~MASK.W;
        }
        if (sdf(xc, yc, zc) > 0) m |= MASK.CENTRE;
        mask[i + nx * (j + ny * k)] = m;
      }
    }
  }
  if (consistentNodes) {
    // A face node is open only between two fluid-centre cells: every open face then carries momentum
    // between control volumes that all evolve, so the central scheme's edge fluxes vanish exactly at
    // the wall (no leak into never-updated nodes). Used with a wall model, where the wall position
    // within a cell is the model's business; a resolved no-slip wall keeps the finer node set.
    const ctr = (i: number, j: number, k: number) => (mask[((i + nx) % nx) + nx * (((j + ny) % ny) + ny * ((k + nz) % nz))]! & MASK.CENTRE) !== 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      let m = mask[c]!;
      const here = ctr(i, j, k);
      if (!(here && ctr(i - 1, j, k))) m &= ~MASK.U;
      if (!(here && ctr(i, j - 1, k))) m &= ~MASK.V;
      if (!(here && (ctr(i, j, k - 1) || (openZ && k === 0)))) m &= ~MASK.W;
      mask[c] = m;
    }
  }
  if (openZ) {
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c0 = i + nx * j;
      if (mask[c0]! & MASK.W) mask[c0]! |= MASK.INFLOW;
      const cg = i + nx * (j + ny * (nz - 1));
      mask[cg] = (mask[cg]! & MASK.W) | MASK.GHOST;
    }
  }
  if (thinWalls) {
    // Cut links between two open nodes of the same component (a sheet between them).
    const sp = [h, h, hz];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      for (let a = 0; a < 3; a++) {
        if (!(mask[c]! & (MASK.U << a))) continue;
        const pos: [number, number, number] = [origin[0] + (i + (a === 0 ? 0 : 0.5)) * h, origin[1] + (j + (a === 1 ? 0 : 0.5)) * h, origin[2] + (k + (a === 2 ? 0 : 0.5)) * hz];
        for (let b = 0; b < 3; b++) {
          const q = ((i + (b === 0 ? 1 : 0)) % nx) + nx * (((j + (b === 1 ? 1 : 0)) % ny) + ny * ((k + (b === 2 ? 1 : 0)) % nz));
          if (!(mask[q]! & (MASK.U << a))) continue;
          if (sdf(pos[0], pos[1], pos[2]) > sp[b]! && sdf(pos[0] + (b === 0 ? h : 0), pos[1] + (b === 1 ? h : 0), pos[2] + (b === 2 ? hz : 0)) > 0) continue;
          if (segmentCrosses(sdf, pos, b, sp[b]!)) mask[c]! |= MASK.CUT << (3 * a + b);
        }
      }
    }
  }
  // A node on the box edge (i = 0) would couple to the far side through the wrap: the tube must
  // keep it solid (resolveConfig checks the margin), so just assert.
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
    if (mask[nx * (j + ny * k)]! & (MASK.U | MASK.V | MASK.W)) throw new Error("buildMask: fluid at the box edge");
  }
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        const ip = ((i + 1) % nx) + nx * (j + ny * k);
        const jp = i + nx * (((j + 1) % ny) + ny * k);
        const kp = i + nx * (j + ny * ((k + 1) % nz));
        const open = (mask[c]! & (MASK.U | MASK.V | MASK.W)) || mask[ip]! & MASK.U || mask[jp]! & MASK.V || mask[kp]! & MASK.W;
        if (open && !(mask[c]! & MASK.GHOST)) mask[c]! |= MASK.UNKNOWN;
      }
    }
  }
  // NEAR: an open node (or an unknown / fluid-centre cell) with a closed or solid neighbour along an
  // axis, or an unknown cell whose centre is solid.
  const nb = new Int32Array(6);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    nb[0] = ((i + nx - 1) % nx) + nx * (j + ny * k);
    nb[1] = ((i + 1) % nx) + nx * (j + ny * k);
    nb[2] = i + nx * (((j + ny - 1) % ny) + ny * k);
    nb[3] = i + nx * (((j + 1) % ny) + ny * k);
    nb[4] = i + nx * (j + ny * ((k + nz - 1) % nz));
    nb[5] = i + nx * (j + ny * ((k + 1) % nz));
    const mc = mask[c]!;
    let near = (mc & (MASK.U | MASK.V | MASK.W | MASK.UNKNOWN)) !== 0 && !(mc & MASK.CENTRE);
    const bits = mc & (MASK.U | MASK.V | MASK.W | MASK.UNKNOWN | MASK.CENTRE);
    for (let q = 0; q < 6 && !near; q++) if ((mask[nb[q]!]! & bits) !== bits) near = true;
    if (near) mask[c] = mc | MASK.NEAR;
  }
  if (thinWalls) {
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      const cut = mask[c]! >>> 8;
      if (!cut) continue;
      mask[c]! |= MASK.NEAR;
      for (let b = 0; b < 3; b++) {
        if (cut & ((1 << b) | (1 << (3 + b)) | (1 << (6 + b)))) {
          mask[((i + (b === 0 ? 1 : 0)) % nx) + nx * (((j + (b === 1 ? 1 : 0)) % ny) + ny * ((k + (b === 2 ? 1 : 0)) % nz))]! |= MASK.NEAR;
        }
      }
    }
  }
  return mask;
}

/** One multigrid level of the pressure operator
 *   (A x)_c = sum over the six faces f of c: beta_f (x_c - x_nb)
 * stored per cell as vec4 (beta of the lower x, y, z faces; diag = the sum of all six). A cell with
 * diag = 0 is not an unknown. Every axis wraps. */
export interface PoissonLevel {
  dims: [number, number, number];
  /** Coarsening factors from the level above (1 for the finest). */
  factor: [number, number, number];
  coef: Float32Array;
  /** The Dirichlet part of each cell's diagonal (open z: the outlet), included in coef's diag. */
  dir: Float32Array;
  unknowns: number;
  /** No Dirichlet anywhere: the all-Neumann (periodic) system, singular up to a constant. */
  singular: boolean;
}

export function fineLevel(g: GridGeom, mask: Uint32Array): PoissonLevel {
  const { nx, ny, nz } = g;
  const bx = 1 / (g.h * g.h);
  const bz = 1 / (g.hz * g.hz);
  const coef = new Float32Array(nx * ny * nz * 4);
  const n = nx * ny * nz;
  // The inflow face is closed (prescribed velocity) and the outlet face's coupling is a Dirichlet
  // term on the last unknown cell's diagonal (p = 0 at the ghost cell's centre).
  const zOpen = (m: number) => (m & MASK.W) !== 0 && (m & (MASK.INFLOW | MASK.GHOST)) === 0;
  const dir = new Float32Array(n);
  for (let c = 0; c < n; c++) {
    const up = (c + nx * ny) % n;
    if (mask[c]! & MASK.UNKNOWN && mask[up]! & MASK.GHOST && mask[up]! & MASK.W) dir[c] = bz;
  }
  fillDiag(nx, ny, nz, coef, (c) => [mask[c]! & MASK.U ? bx : 0, mask[c]! & MASK.V ? bx : 0, zOpen(mask[c]!) ? bz : 0], dir);
  return { dims: [nx, ny, nz], factor: [1, 1, 1], coef, dir, unknowns: countUnknowns(coef), singular: !dir.some((d) => d > 0) };
}

function fillDiag(nx: number, ny: number, nz: number, coef: Float32Array, lower: (c: number) => [number, number, number], dir?: Float32Array): void {
  const n = nx * ny * nz;
  for (let c = 0; c < n; c++) {
    const [a, b, d] = lower(c);
    coef[4 * c] = a;
    coef[4 * c + 1] = b;
    coef[4 * c + 2] = d;
  }
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    const ip = ((i + 1) % nx) + nx * (j + ny * k);
    const jp = i + nx * (((j + 1) % ny) + ny * k);
    const kp = i + nx * (j + ny * ((k + 1) % nz));
    coef[4 * c + 3] = coef[4 * c]! + coef[4 * ip]! + coef[4 * c + 1]! + coef[4 * jp + 1]! + coef[4 * c + 2]! + coef[4 * kp + 2]! + (dir ? dir[c]! : 0);
  }
}

function countUnknowns(coef: Float32Array): number {
  let u = 0;
  for (let c = 3; c < coef.length; c += 4) if (coef[c]! > 0) u++;
  return u;
}

/** Coarsens a level by `factor` (each 1 or 2). With piecewise-constant transfer (restriction = the
 * children's mean, prolongation = injection) the Galerkin operator R A P is, face by face, the sum
 * of the fine face coefficients on the coarse interface over (children per coarse cell); that is
 * twice the rediscretised operator along each halved axis, so it's divided by the axis's factor
 * too -- exactly the rediscretised coefficient on a uniform grid, and the cut faces' smaller
 * coefficients average in. */
export function coarsenLevel(fine: PoissonLevel, factor: [number, number, number]): PoissonLevel {
  const [nx, ny, nz] = fine.dims;
  const [cx, cy, cz] = factor;
  if (nx % cx || ny % cy || nz % cz) throw new Error("coarsenLevel: dims not divisible");
  const Nx = nx / cx, Ny = ny / cy, Nz = nz / cz;
  const children = cx * cy * cz;
  const coef = new Float32Array(Nx * Ny * Nz * 4);
  const fc = fine.coef;
  const lower = (C: number): [number, number, number] => {
    const I = C % Nx;
    const J = Math.floor(C / Nx) % Ny;
    const K = Math.floor(C / (Nx * Ny));
    const out: [number, number, number] = [0, 0, 0];
    for (let kk = 0; kk < cz; kk++) for (let jj = 0; jj < cy; jj++) for (let ii = 0; ii < cx; ii++) {
      const i = I * cx + ii, j = J * cy + jj, k = K * cz + kk;
      const c = i + nx * (j + ny * k);
      if (ii === 0) out[0] += fc[4 * c]!;
      if (jj === 0) out[1] += fc[4 * c + 1]!;
      if (kk === 0) out[2] += fc[4 * c + 2]!;
    }
    return [out[0] / (children * cx), out[1] / (children * cy), out[2] / (children * cz)];
  };
  // The Dirichlet terms coarsen like the faces (Galerkin sum over the children, over children * cz).
  const dir = new Float32Array(Nx * Ny * Nz);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const d = fine.dir[i + nx * (j + ny * k)]!;
    if (d) dir[Math.floor(i / cx) + Nx * (Math.floor(j / cy) + Ny * Math.floor(k / cz))]! += d / (children * cz);
  }
  fillDiag(Nx, Ny, Nz, coef, lower, dir);
  return { dims: [Nx, Ny, Nz], factor, coef, dir, unknowns: countUnknowns(coef), singular: fine.singular };
}

/** The multigrid hierarchy: halve x and y while both stay even and > 4; halve z too when its
 * spacing is no coarser than the cross-section's (semi-coarsening keeps the levels near isotropic,
 * which the point smoother needs). Stops at `maxLevels`. */
export function buildHierarchy(g: GridGeom, mask: Uint32Array, maxLevels = 10, periodicZ = true, semiCoarsenZ = false): PoissonLevel[] {
  return coarsenHierarchy(fineLevel(g, mask), g.h, g.hz, maxLevels, periodicZ, semiCoarsenZ);
}

/** The hierarchy above a given fine level (spacing h across, hz along). */
export function coarsenHierarchy(fine: PoissonLevel, h: number, hz: number, maxLevels = 10, periodicZ = true, semiCoarsenZ = false): PoissonLevel[] {
  const levels = [fine];
  while (levels.length < maxLevels) {
    const [nx, ny, nz] = levels[levels.length - 1]!.dims;
    if (nx % 2 || ny % 2 || nx <= 4 || ny <= 4) break;
    let cz = hz <= 1.5 * h && nz % 2 === 0 && nz > 2 ? 2 : 1;
    // Red-black colouring needs an even period along a wrapped z (an open z has no wrap coupling:
    // its inflow face is closed, so an odd layer count is fine and z just stops coarsening).
    if (semiCoarsenZ && periodicZ && cz === 2 && (nz / 2) % 2 && nz / 2 > 1) cz = 1;
    const next: [number, number, number] = [2, 2, cz];
    if (periodicZ && (nz / cz) % 2 && nz / cz > 1) break;
    levels.push(coarsenLevel(levels[levels.length - 1]!, next));
    h *= 2;
    if (cz === 2) hz *= 2;
  }
  return levels;
}
