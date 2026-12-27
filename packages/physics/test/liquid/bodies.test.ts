import { describe, expect, it } from "vitest";
import { BodyCoupling, bodiesWgsl, boxBody, boxBodyShape, vesselBody, type BodySpec } from "../../src/liquid/bodies";
import type { ShaderConfig } from "../../src/liquid/shaders";
import type { PipelineCache } from "webgpu-compute-kit";
import { droppedBox, floatingBox, insideBodies, stormShip } from "../../src/liquid/scene";
import { Swell } from "../../src/liquid/swell";
import { oceanOf } from "../../src/liquid/ocean";
import { stormSea } from "../../src/liquid/scene";
import { TRAWLER, Vessel } from "../../src/rigid/vessel";

describe("moving bodies (bodies.ts)", () => {
  it("box shapes measure their box", () => {
    const s = boxBodyShape([0.5, 0.25, 0.4]);
    expect(s.sdf(0, 0, 0)).toBeCloseTo(-0.25, 9);
    expect(s.sdf(0.7, 0, 0)).toBeCloseTo(0.2, 9);
    expect(s.radius).toBeCloseTo(Math.hypot(0.5, 0.25, 0.4), 9);
  });

  it("a box displaces its submerged share", () => {
    expect(boxBody("b", [0.5, 0.25, 0.4], 500, [0, 0, 0]).displaced).toBeCloseTo(0.2, 9);
    expect(boxBody("b", [0.15, 0.15, 0.15], 2000, [0, 0, 0]).displaced).toBeCloseTo(0.027, 9);
  });

  it("a vessel starts at its design draft", () => {
    const v = new Vessel(TRAWLER);
    const b = vesselBody("ship", v, [10, 5], 16, Math.PI);
    // the keel (hull frame y = 0) sits a draft under the level
    expect(b.position[1] - v.cg[1]).toBeCloseTo(16 - TRAWLER.draft, 9);
    // bow towards -x: the body's +x turned half round about y
    const [x, y, z, w] = b.rotation!;
    const bx = 1 - 2 * (y * y + z * z), bz = 2 * (x * z - w * y);
    expect(bx).toBeCloseTo(-1, 9);
    expect(bz).toBeCloseTo(0, 9);
  });

  it("writes one field per body and shares shapes", () => {
    const a = boxBody("a", [0.5, 0.5, 0.5], 500, [1, 1, 1]);
    const b = boxBody("b", [0.5, 0.5, 0.5], 500, [3, 1, 1]);
    const w = bodiesWgsl([a, b]);
    expect(w).toContain("fn bodySdf0(");
    expect(w).toContain("fn bodySdf1(");
    expect(w.split(`fn ${a.shape.key}(`).length).toBe(2);
    expect(w).toContain("const BODY_COUNT: u32 = 2u;");
  });

  it("seeding skips the bodies' insides", () => {
    const s = floatingBox();
    const [L, , W] = s.domain;
    expect(insideBodies(s, L / 2, 1.15, W / 2)).toBe(true);
    expect(insideBodies(s, L / 2, 0.85, W / 2)).toBe(false);
    expect(insideBodies(droppedBox(), 1, 1.2, 0.8)).toBe(true);
  });

  it("the storm ship sits in its tank, clear of the wave zone", () => {
    const s = stormShip();
    const b = s.bodies![0]!;
    const w = s.sea!.waves!;
    const [x0, x1, z0, z1] = w.zoneSides ?? [w.zone, w.zone, w.zone, w.zone];
    // the hull's extent in the world, heading pi (bow to -x): its lines about its centre of mass
    const v = new Vessel(TRAWLER);
    const bow = b.position[0] - (v.hi[0] - v.cg[0]), stern = b.position[0] + (v.cg[0] - v.lo[0]);
    // (and a metre or two of wander under the helm's hold to the sides and ahead; astern, a metre into
    // the 50 m downwave zone is forced at (1/50)^2 of full, nothing)
    expect(bow - 2).toBeGreaterThan(x0);
    expect(stern).toBeLessThan(s.domain[0] - x1);
    expect(b.position[2] - TRAWLER.beam / 2 - 2).toBeGreaterThan(z0);
    expect(b.position[2] + TRAWLER.beam / 2 + 2).toBeLessThan(s.domain[2] - z1);
  });
});

describe("Swell (CPU)", () => {
  const scene = stormSea(6);
  const ocean = oceanOf(scene.sea!, 9.81, 1 / 6)!;
  const swell = new Swell(ocean);

  it("is the linear sum at rest positions, carried sideways by the chop", () => {
    const r = new Float64Array(2);
    for (const [x, z] of [[10, 5], [70, 22], [140, 30]] as const) {
      swell.rest(x, z, 60, r);
      // the water resting at r is displaced to (x, z): recompute the displacement there
      const s = ocean.chop * swell.rampAt(60);
      let dx = 0, dz = 0;
      for (const w of ocean.swell) {
        const k = Math.hypot(w.kx, w.kz);
        const th = w.kx * r[0]! + w.kz * r[1]! - w.omega * 60 + w.phase;
        dx -= (w.kx * w.amplitude * Math.sin(th)) / k;
        dz -= (w.kz * w.amplitude * Math.sin(th)) / k;
      }
      expect(r[0]! + s * dx).toBeCloseTo(x, 1);
      expect(r[1]! + s * dz).toBeCloseTo(z, 1);
    }
  });

  it("has the sea's height statistics", () => {
    let sum = 0, sq = 0, n = 0;
    for (let t = 40; t < 140; t += 1.3) for (let x = 0; x < 160; x += 7.3) {
      const h = swell.height(x, 22, t) - swell.level;
      sum += h; sq += h * h; n++;
    }
    const sd = Math.sqrt(sq / n - (sum / n) ** 2);
    // Hs = 4 sigma of the swell's share of 8 m (the chop skews it, not much its spread)
    expect(4 * sd).toBeGreaterThan(0.75 * 4 * Math.sqrt(ocean.variance.swell));
    expect(4 * sd).toBeLessThan(1.25 * 4 * Math.sqrt(ocean.variance.swell));
  });
});

describe("BodyCoupling rigid substeps (maxRigidStep)", () => {
  // advance() is the CPU's half of a step: a stub device and pipeline cache let it run without a GPU.
  (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage ??= { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, MAP_READ: 1 };
  const device = { createBuffer: () => ({ destroy() {} }) } as unknown as GPUDevice;
  const pc = { bind: () => ({}), getPipeline: () => ({}) } as unknown as PipelineCache;
  const buf = {} as GPUBuffer;
  const grid = { nx: 40, ny: 40, nz: 40, dx: 0.05, numCells: 64000, offV: 0, offW: 0, numFaces: 0 };
  const coupling = (specs: BodySpec[]) => new BodyCoupling(device, pc, specs, grid, 9.81, "", { params: buf, apertures: buf, cellType: buf, pressure: buf }, {} as ShaderConfig);
  const dry = (c: BodyCoupling) => c.takeForces(new Float32Array(8 * c.specs.length));

  it("keeps a dry stack at rest at a fluid step of 0.03 s", () => {
    const h = 0.1;
    const stack = () => [0, 1, 2].map((j) => boxBody(`b${j}`, [0.4, h, 0.2], 400, [1, h + j * (2 * h + 0.001), 1]));
    const drift = (maxRigidStep: number) => {
      const c = coupling(stack());
      c.maxRigidStep = maxRigidStep;
      const p0 = c.bodies.map((b) => Array.from(b.p));
      for (let k = 0; k < 70; k++) { c.advance(0.03, 9.81); dry(c); }
      return Math.max(...c.bodies.map((b, i) => Math.hypot(b.p[0]! - p0[i]![0]!, b.p[1]! - p0[i]![1]!, b.p[2]! - p0[i]![2]!)));
    };
    expect(drift(0.006)).toBeLessThan(0.01);
  });

  it("gives every substep the step's water force (a box held up by it stays put)", () => {
    // the water's force read back each step: exactly the box's weight, upward
    const c = coupling([boxBody("float", [0.4, 0.1, 0.2], 500, [1, 1, 1], { waterDensity: 1000 })]);
    c.maxRigidStep = 0.006;
    const weight = c.massOf(0) * 9.81;
    const y0 = c.bodies[0]!.p[1]!;
    for (let k = 0; k < 40; k++) {
      c.advance(0.03, 9.81);
      c.takeForces(new Float32Array([0, weight / 1000, 0, 0, 0, 0, 0, 0]));
    }
    expect(Math.abs(c.bodies[0]!.p[1]! - y0)).toBeLessThan(1e-3);
  });

  it("takes one rigid step per fluid step by default (the ship's motion is unchanged)", () => {
    const run = (set?: number) => {
      const c = coupling(stormShip().bodies!);
      if (set !== undefined) c.maxRigidStep = set;
      for (let k = 0; k < 20; k++) c.advance(0.04, 9.81);
      return [...c.bodies[0]!.p, ...c.bodies[0]!.q];
    };
    expect(coupling(stormShip().bodies!).maxRigidStep).toBe(Infinity);
    expect(run()).toEqual(run(0.04));
    expect(run()).not.toEqual(run(0.01));
  });
});

describe("the drag force model (BodySpec.force: drag)", () => {
  (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage ??= { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, MAP_READ: 1 };
  const device = { createBuffer: () => ({ destroy() {} }) } as unknown as GPUDevice;
  const pc = { bind: () => ({}), getPipeline: () => ({}) } as unknown as PipelineCache;
  const buf = {} as GPUBuffer;
  const dx = 0.05;
  // (a long tank: carried at 1 m/s, the box must not reach the far wall)
  const grid = { nx: 400, ny: 60, nz: 60, dx, numCells: 400 * 60 * 60, offV: 0, offW: 0, numFaces: 0 };
  // what the surface pass would read back: flat water at `level` moving at `u`, over a region of 27 x 27 columns
  const water = (bodies: number, level: number, u: [number, number, number]) => {
    const o = [7, 0, 7], n = [27, 40, 27];
    const v = new Float32Array(bodies * 8 + 8 + 5 * 27 * 27);
    v.set([...o, ...n], bodies * 8);
    for (let k = 0; k < 27 * 27; k++) v.set([level, 1, ...u], bodies * 8 + 8 + 5 * k);
    return v;
  };
  const run = (u: [number, number, number], seconds: number) => {
    const spec: BodySpec = { ...boxBody("crate", [0.4, 0.1, 0.2], 500, [1, 1.05, 1]), force: "drag", drag: { cd: 1, radiation: 1 } };
    const c = new BodyCoupling(device, pc, [spec], grid, 9.81, "", { params: buf, apertures: buf, cellType: buf, pressure: buf, velocity: buf }, {} as ShaderConfig);
    c.maxRigidStep = 0.005;
    const read = water(1, 1, u);
    for (let t = 0; t < seconds; t += 0.02) { c.takeForces(read); c.advance(0.02, 9.81); }
    return c.bodies[0]!;
  };

  it("floats a half-density box at half its height in still water, at rest", () => {
    const b = run([0, 0, 0], 4);
    expect(Math.abs(b.p[1]! - 1)).toBeLessThan(0.01);
    expect(Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!)).toBeLessThan(0.02);
    expect(Math.hypot(b.w[0]!, b.w[1]!, b.w[2]!)).toBeLessThan(0.05);
  });

  it("is carried by moving water up to its speed, not past it", () => {
    const b = run([1, 0, 0], 4);
    expect(b.v[0]!).toBeGreaterThan(0.8);
    expect(b.v[0]!).toBeLessThan(1.05);
    expect(Math.hypot(b.w[0]!, b.w[1]!, b.w[2]!)).toBeLessThan(0.2);
  });
});

describe("body limits (BodySpec.limits)", () => {
  (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage ??= { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, MAP_READ: 1 };
  const device = { createBuffer: () => ({ destroy() {} }) } as unknown as GPUDevice;
  const pc = { bind: () => ({}), getPipeline: () => ({}) } as unknown as PipelineCache;
  const buf = {} as GPUBuffer;
  const grid = { nx: 200, ny: 200, nz: 200, dx: 0.05, numCells: 8e6, offV: 0, offW: 0, numFaces: 0 };
  it("caps a thrown body's speed and spin, and counts the clamps", () => {
    const spec: BodySpec = { ...boxBody("thrown", [0.1, 0.1, 0.1], 500, [5, 5, 5], { velocity: [10, 0, 0] }), spin: [0, 30, 0], limits: { speed: 2, spin: 5 } };
    const c = new BodyCoupling(device, pc, [spec], grid, 9.81, "", { params: buf, apertures: buf, cellType: buf, pressure: buf }, {} as ShaderConfig);
    c.takeForces(new Float32Array(8));
    c.advance(0.01, 9.81);
    const b = c.bodies[0]!;
    expect(Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!)).toBeLessThanOrEqual(2 + 1e-9);
    expect(Math.hypot(b.w[0]!, b.w[1]!, b.w[2]!)).toBeLessThanOrEqual(5 + 1e-9);
    expect(c.limitHits).toBe(1);
    expect(c.limitSteps).toBe(1);
  });
});
