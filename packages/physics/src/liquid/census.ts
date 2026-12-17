import { insideSolid, type GridLayout, type Scene } from "./scene.js";

/** Liquid-quality statistics from a particle readback: the physics side of the benchmark,
 * so an optimization that changes the result shows up next to the one that changes speed. */
export interface Census {
  /** Live particles (not deleted by the narrow band or a drain). */
  particles: number;
  /** Fraction of the particle slots that are dead: drained, out through an open side, or
   * absorbed by the narrow band. */
  goneFraction: number;
  /** Particles with a non-finite position or velocity. */
  nonFinite: number;
  /** Particles outside the tank. */
  outside: number;
  /** Particles inside scene solids (walls, pipes). */
  inSolid: number;
  /** "Bulk" cells: all six neighbours hold at least BULK_NEIGHBOUR_MIN particles. Chosen by
   * the neighbours only, so the cell's own count is an unbiased sample of the bulk. */
  bulkCells: number;
  /** Mean particles per bulk cell (seeded at PARTICLES_PER_CELL). */
  bulkPpc: number;
  /** Fraction of bulk cells holding fewer than POROUS_BELOW particles -- small voids inside
   * the liquid (the phase field there drops below 1). */
  porosity: number;
  /** Largest particle speed, m/s. */
  maxSpeed: number;
  /** Fraction of particles below `splitY`, when given (glugging: water that has drained). */
  belowFraction: number;
}

export const BULK_NEIGHBOUR_MIN = 6;
export const POROUS_BELOW = 4;

export function particleCensus(
  scene: Scene,
  grid: GridLayout,
  positions: Float32Array,
  velocities: Float32Array,
  count: number,
  splitY = -Infinity,
): Census {
  const cells = new Uint16Array(grid.numCells);
  const domain = [grid.nx * grid.dx, grid.ny * grid.dx, grid.nz * grid.dx];
  let dead = 0;
  let nonFinite = 0;
  let outside = 0;
  let inSolid = 0;
  let below = 0;
  let maxSpeed = 0;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 4]!;
    const y = positions[i * 4 + 1]!;
    const z = positions[i * 4 + 2]!;
    const vx = velocities[i * 4]!;
    const vy = velocities[i * 4 + 1]!;
    const vz = velocities[i * 4 + 2]!;
    if (x < 0) {
      dead++;
      continue;
    }
    if (![x, y, z, vx, vy, vz].every(Number.isFinite)) {
      nonFinite++;
      continue;
    }
    maxSpeed = Math.max(maxSpeed, Math.hypot(vx, vy, vz));
    if (y < splitY) below++;
    if (x < 0 || y < 0 || z < 0 || x > domain[0]! || y > domain[1]! || z > domain[2]!) {
      outside++;
      continue;
    }
    if (insideSolid(scene, [x, y, z])) inSolid++;
    const ci = Math.min(Math.floor(x / grid.dx), grid.nx - 1);
    const cj = Math.min(Math.floor(y / grid.dx), grid.ny - 1);
    const ck = Math.min(Math.floor(z / grid.dx), grid.nz - 1);
    const c = ci + grid.nx * (cj + grid.ny * ck);
    cells[c] = Math.min(cells[c]! + 1, 0xffff);
  }
  const at = (i: number, j: number, k: number) => cells[i + grid.nx * (j + grid.ny * k)]!;
  let bulkCells = 0;
  let bulkSum = 0;
  let porous = 0;
  for (let k = 1; k < grid.nz - 1; k++)
    for (let j = 1; j < grid.ny - 1; j++)
      for (let i = 1; i < grid.nx - 1; i++) {
        const minNeighbour = Math.min(at(i - 1, j, k), at(i + 1, j, k), at(i, j - 1, k), at(i, j + 1, k), at(i, j, k - 1), at(i, j, k + 1));
        if (minNeighbour < BULK_NEIGHBOUR_MIN) continue;
        const own = at(i, j, k);
        bulkCells++;
        bulkSum += own;
        if (own < POROUS_BELOW) porous++;
      }
  return {
    particles: count - dead,
    goneFraction: count > 0 ? dead / count : 0,
    nonFinite,
    outside,
    inSolid,
    bulkCells,
    bulkPpc: bulkCells > 0 ? bulkSum / bulkCells : 0,
    porosity: bulkCells > 0 ? porous / bulkCells : 0,
    maxSpeed,
    belowFraction: count > 0 ? below / count : 0,
  };
}
