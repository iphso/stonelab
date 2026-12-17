import { beforeAll, describe, expect, it } from "vitest";
import { createStorageBuffer, readBuffers, requestComputeDevice } from "webgpu-compute-kit";
import { resolveConfig, type Solver3DConfig } from "../../../src/solver3d/config.js";
import { buildHierarchy, buildMask, gridGeom, makeSdf, MASK } from "../../../src/solver3d/geometry.js";
import { initialScalars, initialVelocity } from "../../../src/solver3d/init.js";
import { PeriodicPoisson, SC } from "../../../src/solver3d/poisson.js";
import { Solver3D } from "../../../src/solver3d/solver.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const base = (over: Partial<Solver3DConfig> = {}): Solver3DConfig => ({
  grid: { nx: 32, ny: 32, nz: 16, h: 2 / 26, hz: 2 / 26 },
  geometry: { tube: { radius: 1 } },
  fluid: { nu: 0.01 },
  sgs: { model: "none" },
  time: { tEnd: 1 },
  ...over,
});

/** CPU (A x)_c for a level's dense coefficients. */
function residual(dims: [number, number, number], coef: Float32Array, x: Float32Array, b: Float32Array): { rr: number; bb: number } {
  const [nx, ny, nz] = dims;
  const at = (i: number, j: number, k: number) => ((i + nx) % nx) + nx * (((j + ny) % ny) + ny * ((k + nz) % nz));
  let rr = 0, bb = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = at(i, j, k);
    if (coef[4 * c + 3]! <= 0) continue;
    const off = coef[4 * c]! * x[at(i - 1, j, k)]! + coef[4 * at(i + 1, j, k)]! * x[at(i + 1, j, k)]!
      + coef[4 * c + 1]! * x[at(i, j - 1, k)]! + coef[4 * at(i, j + 1, k) + 1]! * x[at(i, j + 1, k)]!
      + coef[4 * c + 2]! * x[at(i, j, k - 1)]! + coef[4 * at(i, j, k + 1) + 2]! * x[at(i, j, k + 1)]!;
    const r = b[c]! - (coef[4 * c + 3]! * x[c]! - off);
    rr += r * r;
    bb += b[c]! ** 2;
  }
  return { rr, bb };
}

describe.skipIf(!hasGpu)("solver3d on the GPU", () => {
  it("MGPCG solves the immersed-tube Poisson problem (dense and mask coefficients agree)", async () => {
    const c = resolveConfig(base({ grid: { nx: 48, ny: 48, nz: 32, h: 2 / 40, hz: 4 / 40 } }));
    const g = gridGeom(c);
    const mask = buildMask(g, makeSdf(c));
    const H = buildHierarchy(g, mask);
    const n = g.nx * g.ny * g.nz;
    const coef = H[0]!.coef;
    const b = new Float32Array(n);
    let s = 0, cnt = 0;
    for (let i = 0; i < n; i++) if (coef[4 * i + 3]! > 0) { b[i] = Math.sin(0.37 * i) + Math.cos(0.011 * i); s += b[i]!; cnt++; }
    for (let i = 0; i < n; i++) if (coef[4 * i + 3]! > 0) b[i]! -= s / cnt;
    const results: Float32Array[] = [];
    for (const useMask of [false, true]) {
      const xb = createStorageBuffer(device, 4 * n), bb = createStorageBuffer(device, 4 * n), mb = createStorageBuffer(device, 4 * n);
      device.queue.writeBuffer(bb, 0, b);
      device.queue.writeBuffer(mb, 0, mask as Uint32Array<ArrayBuffer>);
      const P = new PeriodicPoisson(device, H, xb, bb, { tol: 1e-6, maxIter: 60, preSmooth: 1, coarsestSweeps: 16 }, useMask ? { mask: mb, h: g.h, hz: g.hz } : undefined);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      P.encode(pass);
      pass.end();
      device.queue.submit([enc.finish()]);
      const [x, sc] = await readBuffers(device, [{ buffer: xb, byteLength: 4 * n }, { buffer: P.scalars, byteLength: 4 * SC.COUNT }]);
      expect(sc![SC.CONV]).toBe(1);
      expect(sc![SC.ITER]).toBeLessThan(30);
      const { rr, bb: b2 } = residual([g.nx, g.ny, g.nz], coef, x!, b);
      expect(Math.sqrt(rr / b2)).toBeLessThan(3e-6);
      results.push(x!);
      P.destroy();
    }
    let diff = 0, mag = 0;
    for (let i = 0; i < n; i++) { diff = Math.max(diff, Math.abs(results[0]![i]! - results[1]![i]!)); mag = Math.max(mag, Math.abs(results[0]![i]!)); }
    expect(diff).toBeLessThan(1e-4 * mag);
  });

  it("projection leaves the field discretely divergence-free and solid nodes at rest", async () => {
    const s = new Solver3D(device, base({ init: { type: "turbulent", bulk: 1, amplitude: 1, seed: 5 } }));
    const v0 = initialVelocity(s.config, s.geom, s.mask);
    // Spoil the divergence-free initial field with noise on the open nodes.
    for (let i = 0; i < s.n; i++) for (let a = 0; a < 3; a++) if (s.mask[i]! & (MASK.U << a)) v0[4 * i + a]! += 0.3 * Math.sin(1.7 * i + a);
    await s.setState(v0);
    const { vel } = await s.readState();
    const { nx, ny, nz, h, hz } = s.geom;
    const at = (i: number, j: number, k: number) => ((i + nx) % nx) + nx * (((j + ny) % ny) + ny * ((k + nz) % nz));
    let maxDiv = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = at(i, j, k);
      if (!(s.mask[c]! & MASK.UNKNOWN)) continue;
      const d = (vel[4 * at(i + 1, j, k)]! - vel[4 * c]!) / h + (vel[4 * at(i, j + 1, k) + 1]! - vel[4 * c + 1]!) / h + (vel[4 * at(i, j, k + 1) + 2]! - vel[4 * c + 2]!) / hz;
      maxDiv = Math.max(maxDiv, Math.abs(d));
      for (let a = 0; a < 3; a++) if (!(s.mask[c]! & (MASK.U << a))) expect(vel[4 * c + a]).toBe(0);
    }
    expect((maxDiv * h) / 1.0).toBeLessThan(1e-4);
    s.destroy();
  });

  it("laminar Poiseuille is (nearly) a steady state of the discrete equations", async () => {
    const s = new Solver3D(device, base({ fluid: { nu: 1 }, forcing: { fz: 4 }, init: { type: "poiseuille", bulk: 0.5 } }));
    await s.setState(initialVelocity(s.config, s.geom, s.mask));
    const before = await s.diagnostics();
    s.setDt(s.stableDt(1e-12));
    s.advance(200);
    const after = await s.diagnostics();
    expect(Math.abs(after.bulk / before.bulk - 1)).toBeLessThan(2e-3);
    expect(after.maxDivergence).toBeLessThan(1e-5);
    s.destroy();
  });

  it("a uniform scalar stays uniform under a random flow with adiabatic walls", async () => {
    const s = new Solver3D(device, base({
      init: { type: "turbulent", bulk: 1, amplitude: 0.5, seed: 9 },
      scalars: [{ name: "T", kappa: 1e-3, wall: { type: "neumann", flux: 0 }, initial: 2.5 }],
    }));
    await s.setState(initialVelocity(s.config, s.geom, s.mask), initialScalars(s.config, s.n));
    s.setDt(0.5 * s.stableDt(40));
    s.advance(50);
    const { scalars } = await s.readState();
    let dev = 0;
    for (let i = 0; i < s.n; i++) if (s.mask[i]! & MASK.CENTRE) dev = Math.max(dev, Math.abs(scalars[4 * i]! - 2.5));
    expect(dev).toBeLessThan(1e-4);
    s.destroy();
  });
});

describe.skipIf(!hasGpu)("solver3d spray on the GPU", () => {
  it("two-way drop heat and mass exchange conserves total water (vapour + drops)", async () => {
    const rho = 1.15;
    const s = new Solver3D(device, base({
      grid: { nx: 32, ny: 32, nz: 16, h: 0.02, hz: 0.02 },
      geometry: { tube: { radius: 0.28 } },
      fluid: { nu: 1.6e-5, rho },
      gravity: [0, 0, -9.81],
      scalars: [
        { name: "T", kappa: 2.2e-5, wall: { type: "neumann", flux: 0 }, initial: 35 },
        { name: "w", kappa: 2.6e-5, wall: { type: "neumann", flux: 0 }, initial: 0.02 },
      ],
      spray: { injectors: [{ z: 0.2, flowKgS: 0.05, T: 8, dMmd: 300e-6, gsd: 1.3, v0: 3, coneHalfAngleDeg: 40 }], classes: 2, perStep: 8, tMax: 5,
               thermo: { T: 0, w: 1, dropModel: "as_conduction", lowMach: false } },
      time: { tEnd: 1, dt: 1e-3 },
    }));
    await s.setState(initialVelocity(s.config, s.geom, s.mask), initialScalars(s.config, s.n));
    // Vapour per cell = rho_d w V with the dry-air mass of the state before the step: the drops' sources
    // are converted with the cells' dry-air mass at the state they exchanged with (a cooled cell's extra
    // air arrives through the low-Mach divergence, not by changing w).
    let rdRef: Float64Array | null = null;
    const water = async () => {
      const { scalars } = await s.readState();
      if (!rdRef) rdRef = Float64Array.from({ length: s.n }, (_, i) => {
        const T = scalars[4 * i]!, w = scalars[4 * i + 1]!;
        return (101325 - (w * 101325) / (0.622 + w)) / (287.05 * (T + 273.15));
      });
      let vap = 0;
      for (let i = 0; i < s.n; i++) if (s.mask[i]! & MASK.CENTRE) vap += rdRef[i]! * scalars[4 * i + 1]! * 0.02 ** 3;
      const p = await s.parcels!.readParcels();
      let liq = 0;
      for (let k = 0; k < s.parcels!.capacity; k++) {
        if (p.pos[4 * k + 3] !== 1 || p.vel[4 * k + 3]! < 0) continue;
        liq += p.prop[4 * k + 3]! * 998 * (4 / 3) * Math.PI * p.prop[4 * k]! ** 3;
      }
      const f = await s.parcels!.readFates();
      const gone = f.byClass.reduce((t, c) => t + c.top + c.bottom + c.wall + c.hover + c.evaporated, 0);
      return { vap, liq: liq + gone, gone };
    };
    s.advance(40);
    const a = await water();
    s.advance(1);
    const b = await water();
    // One step: the cells' dry-air mass barely moves (the Boussinesq gas carries w, not a dry-air mass
    // following T), so vapour = sum rho_d(T, w) w V is the conserved measure over the step. The step's
    // newly injected parcels enter liq; subtract the injection. (liq: drops in flight + their fates.)
    const injected = 0.05 * 1 * 1e-3;
    const dvap = b.vap - a.vap;
    const dliq = b.liq - a.liq - injected;
    expect(Math.abs(dvap)).toBeGreaterThan(1e-7);                // there is exchange (condensation on cold drops)
    expect(Math.abs(dvap + dliq)).toBeLessThan(0.03 * Math.abs(dvap) + 1e-10);
    s.destroy();
  });
});
