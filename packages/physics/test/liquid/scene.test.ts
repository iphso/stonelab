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

describe("the tsunami's debris", () => {
  it("rests on the set until the water comes (bodies on the solids, short rigid steps)", async () => {
    const { tsunami } = await import("../../src/liquid/scene.js");
    const { solidStatics } = await import("../../src/liquid/solids.js");
    const { RigidWorld, staticPlane } = await import("../../src/rigid/world.js");
    const s = tsunami(36);
    expect(s.bodies!.length).toBe(45);
    expect(s.bodies!.every((b) => b.force === "drag" && b.limits)).toBe(true);
    expect(s.dressing!.debris!.map((d) => d.body)).toEqual(s.bodies!.map((_, i) => i));
    const w = new RigidWorld({ gravity: [0, -9.81, 0], sleepSpeed: 0, iterations: 4 });
    w.statics.push(staticPlane([0, 1, 0], [0, 0, 0]), ...solidStatics(s.solid!, [0, 0], [10, 3], 0.05));
    // (the boats float: here, with no water, they would sink -- only what stands on the set)
    const dry = s.bodies!.filter((b) => !b.name.startsWith("boat"));
    const bs = dry.map((b) => w.add({ shape: b.rigid, density: b.density, position: [...b.position], ...(b.rotation ? { rotation: [...b.rotation] } : {}) }));
    const p0 = bs.map((b) => Array.from(b.p));
    for (let t = 0; t < 1; t += s.bodyMaxStep!) w.step(s.bodyMaxStep!);
    const drift = Math.max(...bs.map((b, i) => Math.hypot(b.p[0]! - p0[i]![0]!, b.p[1]! - p0[i]![1]!, b.p[2]! - p0[i]![2]!)));
    expect(drift).toBeLessThan(0.005);
  });
});

describe("Scene.speedLimit", () => {
  it("caps the particles' speed in G2P only when the scene asks", async () => {
    const { g2pAdvectSource } = await import("../../src/liquid/shaders.js");
    const cap = /v = v \* min\(1\.0, ([0-9.]+) \/ max\(length\(v\), 1e-6\)\);/;
    expect(g2pAdvectSource({ twoPhase: false })).not.toMatch(cap);
    expect(g2pAdvectSource({ twoPhase: false, speedLimit: 8 }).match(cap)?.[1]).toBe("8.000000");
  });

  it("sits well above the tsunami's own flow", async () => {
    const { tsunami } = await import("../../src/liquid/scene.js");
    const s = tsunami(24);
    expect(s.speedLimit).toBe(8);
    // the bore's starting flow, and free fall from the domain's top
    for (let x = 0; x < s.domain[0]; x += 0.25) expect(Math.hypot(...s.initialVelocity!.at([x, 0.1, 1]))).toBeLessThan(s.speedLimit! / 2);
    expect(Math.sqrt(2 * s.gravity * s.domain[1])).toBeLessThan(s.speedLimit!);
  });
});

describe("Scene.maxStep", () => {
  it("holds the step down however slow the flow, frame boundaries still landing exactly", () => {
    const dx = 1 / 94;
    expect(chooseStep(0.9, 0.5, 4, dx)).toBeCloseTo((4 * dx) / 0.5);
    // a long preroll in steps of at most a film frame, equal ones
    const dt = chooseStep(0.9, 0.5, 4, dx, 1 / 150);
    expect(dt).toBeLessThanOrEqual(1 / 150 + 1e-12);
    expect(0.9 / dt).toBeCloseTo(Math.round(0.9 / dt), 6);
    // a film frame itself is still one step at that pace
    expect(chooseStep(1 / 150, 0.5, 4, dx, 1 / 150)).toBeCloseTo(1 / 150);
  });

  it("keeps the tsunami's preroll at its frames' step", async () => {
    const { tsunami } = await import("../../src/liquid/scene.js");
    const s = tsunami(94);
    expect(s.maxStep).toBeCloseTo(1 / 150);
  });

  it("gives the tsunami's run-up jets room to arc and fall back", async () => {
    const { tsunami } = await import("../../src/liquid/scene.js");
    const s = tsunami(94);
    // the run-up jets reach ~1.3 m: room above them to arc and fall back, not a lid to pile under
    expect(s.domain[1]).toBeGreaterThanOrEqual(1.6);
  });
});

describe("the tsunami's variants (TsunamiOptions)", () => {
  it("crops the set to a window: the set moved along z, the bodies outside left out, debris renumbered", async () => {
    const { tsunami } = await import("../../src/liquid/scene.js");
    const { terrainHeight } = await import("../../src/liquid/solids.js");
    const full = tsunami(36);
    const s = tsunami(36, 4, { crop: { x1: 8.8, y1: 1.2, z0: 0.65, z1: 1.85 }, whitewaterSlots: 8e6, bandHeadroom: 2.5 });
    expect(s.domain[0]).toBeCloseTo(8.8);
    expect(s.domain[1]).toBeCloseTo(1.2);
    expect(s.domain[2]).toBeCloseTo(1.2);
    expect(s.open).toMatchObject({ x1: true });
    expect(s.open!.y1).toBeFalsy();
    expect(s.sink!.test([4, 1.19, 0.5])).toBe(true);
    expect(s.sink!.test([4, 1.1, 0.5])).toBe(false);
    expect(s.whitewaterSlots).toBe(8e6);
    expect(s.bandHeadroom).toBe(2.5);
    expect(s.bodies!.length).toBeGreaterThan(0);
    expect(s.bodies!.length).toBeLessThan(full.bodies!.length);
    for (const b of s.bodies!) {
      const r = b.rigid.radius;
      expect(b.position[0] + r).toBeLessThan(8.8);
      expect(b.position[2] - r).toBeGreaterThan(0);
      expect(b.position[2] + r).toBeLessThan(1.2);
    }
    expect(s.dressing!.debris!.map((d) => d.body)).toEqual(s.bodies!.map((_, i) => i));
    // the same ground, moved by -z0
    const t = (sc: typeof s) => (sc.solid!.shapes.find((x) => x.kind === "terrain") as { terrain: Parameters<typeof terrainHeight>[0] }).terrain;
    for (const [x, z] of [[2, 0.2], [5, 0.9], [6.5, 1.5]] as const) expect(terrainHeight(t(s), x, z - 0.65)).toBeCloseTo(terrainHeight(t(full), x, z), 9);
    // the wave inside the window, its flow unchanged
    for (const b of s.liquid) { expect(b.min[2]).toBeGreaterThanOrEqual(0); expect(b.max[2]).toBeLessThanOrEqual(1.2 + 1e-9); expect(b.max[0]).toBeLessThanOrEqual(8.8); }
    expect(s.initialVelocity!.at([1, 0.2, 0.5])).toEqual(full.initialVelocity!.at([1, 0.2, 1.15]));
  });

  it("puts a reef off the quay and a steeper front", async () => {
    const { tsunami } = await import("../../src/liquid/scene.js");
    const { terrainHeight } = await import("../../src/liquid/solids.js");
    const plain = tsunami(36), s = tsunami(36, 4, { reef: { x0: 5.9, x1: 6.2, crest: 0.2 }, frontWidth: 0.15 });
    const t = (sc: typeof s) => (sc.solid!.shapes.find((x) => x.kind === "terrain") as { terrain: Parameters<typeof terrainHeight>[0] }).terrain;
    expect(terrainHeight(t(s), 4.5, 1.5)).toBeCloseTo(terrainHeight(t(plain), 4.5, 1.5), 9);
    expect(terrainHeight(t(s), 6.7, 1.5)).toBeCloseTo(terrainHeight(t(plain), 6.7, 1.5), 9);
    const { profileAt } = await import("../../src/liquid/solids.js");
    expect(profileAt(t(s).alongX, 6.2) + t(s).ridges![0]!.height).toBeCloseTo(0.2, 9);
    expect(terrainHeight(t(s), 6.2, 1.5) - terrainHeight(t(plain), 6.2, 1.5)).toBeGreaterThan(0.05);
    // the steeper face: the plateau's speed falls off faster around the front
    const u = (sc: typeof s, x: number) => sc.initialVelocity!.at([x, 0.1, 1])[0];
    expect(u(s, 2.9)).toBeLessThan(u(plain, 2.9));
    expect(() => tsunami(36, 4, { reef: { x0: 6.5, x1: 6.0, crest: 0.2 } })).toThrow();
  });
});
