import { describe, expect, it } from "vitest";
import { chooseStep, damBreak, gridLayout, PARTICLES_PER_CELL, seedParticles } from "../../src/liquid/scene.js";

describe("gridLayout", () => {
  it("packs u, v, w faces back to back", () => {
    const grid = gridLayout({ ...damBreak(10), domain: [2, 1, 0.5] });
    expect([grid.nx, grid.ny, grid.nz]).toEqual([20, 10, 5]);
    expect(grid.offV).toBe(21 * 10 * 5);
    expect(grid.offW).toBe(grid.offV + 20 * 11 * 5);
    expect(grid.numFaces).toBe(grid.offW + 20 * 10 * 6);
  });
});

describe("seedParticles", () => {
  it("fills exactly the liquid cells, PARTICLES_PER_CELL each, inside their cell", () => {
    const scene = damBreak(16);
    const grid = gridLayout(scene);
    const { positions } = seedParticles(scene, grid);
    let expectedCells = 0;
    for (let k = 0; k < grid.nz; k++)
      for (let j = 0; j < grid.ny; j++)
        for (let i = 0; i < grid.nx; i++) {
          const c = [(i + 0.5) * grid.dx, (j + 0.5) * grid.dx, (k + 0.5) * grid.dx];
          if (c[0]! < 1.228 && c[1]! < 0.55 && c[2]! < 1.0) expectedCells++;
        }
    expect(positions.length / 4).toBe(expectedCells * PARTICLES_PER_CELL);
    for (let p = 0; p < positions.length; p += 4) {
      expect(positions[p]!).toBeGreaterThanOrEqual(0);
      expect(positions[p + 1]!).toBeLessThan(0.55 + grid.dx);
      expect(positions[p + 3]).toBe(0);
    }
  });
});

describe("chooseStep", () => {
  it("splits the frame into equal steps no larger than the CFL step", () => {
    const dx = 1 / 32;
    const dt = chooseStep(1 / 60, 4, 4, dx);
    expect(dt).toBeLessThanOrEqual((4 * dx) / 4 + 1e-12);
    expect(Number.isInteger(Math.round((1 / 60) / dt))).toBe(true);
    expect((1 / 60 / dt) % 1).toBeCloseTo(0, 9);
  });

  it("takes the whole frame when the flow is slow", () => {
    expect(chooseStep(1 / 60, 0, 4, 1 / 32)).toBeCloseTo(1 / 60, 12);
  });
});

describe("seedBall", () => {
  it("fills a sphere at PARTICLES_PER_CELL density, inside the tank", async () => {
    const { seedBall } = await import("../../src/liquid/scene.js");
    const grid = gridLayout(damBreak(32));
    const r = 0.15;
    const { positions, velocities } = seedBall([1.5, 0.6, 0.5], r, [0, -1, 0], grid, 1e9, 7);
    const expected = ((4 / 3) * Math.PI * r ** 3 * PARTICLES_PER_CELL) / grid.dx ** 3;
    expect(positions.length / 4).toBeGreaterThan(expected * 0.9);
    expect(positions.length / 4).toBeLessThan(expected * 1.1);
    for (let p = 0; p < positions.length; p += 4) {
      expect(Math.hypot(positions[p]! - 1.5, positions[p + 1]! - 0.6, positions[p + 2]! - 0.5)).toBeLessThanOrEqual(r);
      expect(velocities[p + 1]).toBe(-1);
    }
  });

  it("clips to the tank and respects the particle budget", async () => {
    const { seedBall } = await import("../../src/liquid/scene.js");
    const grid = gridLayout(damBreak(32));
    const { positions } = seedBall([0.05, 0.05, 0.05], 0.2, [0, 0, 0], grid, 1e9, 3);
    for (let p = 0; p < positions.length; p++) if (p % 4 !== 3) expect(positions[p]!).toBeGreaterThanOrEqual(0);
    expect(seedBall([1.5, 0.5, 0.5], 0.2, [0, 0, 0], grid, 100, 3).positions.length / 4).toBeLessThanOrEqual(100);
  });
});

describe("glugging scene", () => {
  it("is a sealed pair of containers joined only through the pipe", async () => {
    const { glugging } = await import("../../src/liquid/scene.js");
    const scene = glugging(80);
    const { insideSolid } = await import("../../src/liquid/scene.js");
    const solid = (p: [number, number, number]) => insideSolid(scene, p);
    expect(solid([0.25, 0.475, 0.25])).toBe(false); // pipe centre
    expect(solid([0.25 + 0.049, 0.475, 0.25])).toBe(false); // just inside the pipe wall
    expect(solid([0.25 + 0.051, 0.475, 0.25])).toBe(true); // just outside it
    expect(solid([0.05, 0.475, 0.05])).toBe(true); // the slab
    expect(solid([0.05, 0.3, 0.05])).toBe(false); // lower container
    expect(solid([0.05, 0.7, 0.05])).toBe(false); // upper container
    expect(scene.airDensity).toBeGreaterThan(0);

  });

  it("seeds water only in the upper container, none in the slab or pipe", async () => {
    const { glugging } = await import("../../src/liquid/scene.js");
    const scene = glugging(40);
    const grid = gridLayout(scene);
    const { positions } = seedParticles(scene, grid);
    expect(positions.length).toBeGreaterThan(0);
    for (let p = 0; p < positions.length; p += 4) expect(positions[p + 1]!).toBeGreaterThanOrEqual(0.5);
  });
});
