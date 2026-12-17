import { describe, expect, it } from "vitest";
import { particleCensus } from "../../src/liquid/census.js";
import { gridLayout, PARTICLES_PER_CELL, seedParticles, stillPool } from "../../src/liquid/scene.js";

describe("particleCensus", () => {
  const scene = stillPool(16);
  const grid = gridLayout(scene);
  const { positions, velocities } = seedParticles(scene, grid);
  const count = positions.length / 4;

  it("reads a freshly seeded pool as uniform, void-free bulk", () => {
    const c = particleCensus(scene, grid, positions, velocities, count);
    expect(c.nonFinite + c.outside + c.inSolid).toBe(0);
    expect(c.bulkCells).toBeGreaterThan(0);
    expect(c.bulkPpc).toBeCloseTo(PARTICLES_PER_CELL, 5);
    expect(c.porosity).toBe(0);
    expect(c.maxSpeed).toBe(0);
  });

  it("counts voids, bad values and escapes", () => {
    const pos = positions.slice();
    const vel = velocities.slice();
    // Empty one interior bulk cell by moving its particles far out of the tank.
    const target = [3, 2, 3].map((c) => (c + 0.5) * grid.dx);
    let moved = 0;
    for (let i = 0; i < count; i++) {
      if ([0, 1, 2].every((a) => Math.floor(pos[i * 4 + a]! / grid.dx) === Math.floor(target[a]! / grid.dx))) {
        pos[i * 4 + 1] = 99;
        moved++;
      }
    }
    vel[1] = NaN;
    const c = particleCensus(scene, grid, pos, vel, count);
    expect(moved).toBe(PARTICLES_PER_CELL);
    expect(c.porosity).toBeGreaterThan(0);
    expect(c.outside).toBe(moved);
    expect(c.nonFinite).toBe(1);
  });
});
