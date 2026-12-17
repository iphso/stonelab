// Kinetic atoms on the GPU against the CPU reference (kinetic.ts): same grid, input and seed. f32 parts the
// histories after a while, so agreement is statistical; the particle ledger is exact in integers, and a run is
// bit-reproducible (fixed-point tallies).
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { polygon } from "../../../src/numeric";
import { NeutralGrid2D } from "../../../src/neutrals";
import { solveKinetic, type KineticInput } from "../../../src/neutrals/kinetic";
import { GpuKinetic } from "../../../src/neutrals/kinetic-gpu";

const MD = 2 * 1.66053906660e-27;
const box = (nR: number, nZ: number, R0 = 1, R1 = 2, Z0 = -1, Z1 = 0) =>
  new NeutralGrid2D({ R0, R1, Z0, Z1, nR, nZ, wall: polygon([R0, R1, R1, R0], [Z0, Z0, Z1, Z1]) });
const fill = (g: NeutralGrid2D, x: number) => new Float64Array(g.nR * g.nZ).fill(x);
let device: GPUDevice;

/** A divertor-like case: point-ish source near the floor, ionisation and CX rising with height, hot flowing ions,
 * a pumped floor strip, molecules returned from the walls, thermal re-emission. */
function divertor(g: NeutralGrid2D, histories: number): KineticInput {
  const nC = g.nR * g.nZ, S = fill(g, 0), nuIz = fill(g, 0), nuCx = fill(g, 0), Ti = fill(g, 0), kLoss = fill(g, 0);
  const upar = fill(g, 0), bR = fill(g, 0), bZ = fill(g, 0), bPhi = fill(g, 0);
  for (let i = 0; i < g.nR; i++) for (let j = 0; j < g.nZ; j++) {
    const c = i * g.nZ + j, h = (g.Zc[j] + 1); // 0 at the floor, 1 at the top
    nuIz[c] = 3e3 + 4e4 * h * h; nuCx[c] = 1e4 + 8e4 * h; Ti[c] = 2 + 30 * h; kLoss[c] = i > g.nR - 3 ? 2e3 : 0;
    upar[c] = -2e4 * h; bR[c] = 0.1; bZ[c] = -0.15; bPhi[c] = Math.sqrt(1 - 0.01 - 0.0225);
  }
  for (let i = 3; i < 7; i++) S[i * g.nZ + 1] = 1e21;
  return {
    S, sourceTemp: 3, nuIz, nuCx, kLoss, Ti, flow: { upar, bR, bZ, bPhi }, mass: MD, histories, seed: 11,
    albedo: (R, Z) => (Z < -0.99 && R > 1.6 ? 0.3 : 0.98), returnFraction: () => 0.5, wall: { kind: "thermal", temp: 0.05 },
  };
  void nC;
}

describe("kinetic atoms, GPU vs CPU", () => {
  beforeAll(async () => {
    ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
  });

  it("closes its particle ledger exactly, gives iz = nu_iz n, and reproduces itself bit for bit", async () => {
    const g = box(12, 12), gk = new GpuKinetic(device, g, 4096);
    for (const rouletteBelow of [0.01, 0]) {
      const inp = { ...divertor(g, 20000), rouletteBelow, cutoff: 1e-11 };
      const r = await gk.solve(inp), L = r.ledgerUnits;
      expect(L.residual).toBe(0n);
      expect(L.absorbed).toBeGreaterThan(0n); expect(L.pumped).toBeGreaterThan(0n);
      if (rouletteBelow === 0) { expect(L.killed).toBe(0n); expect(Number(L.truncated) / Number(L.source)).toBeLessThan(1e-10); }
      else expect(L.killed).toBeGreaterThan(0n);
      expect(Math.abs(r.balance.residual) / r.balance.source).toBeLessThan(1e-14);
      for (let c = 0; c < r.n.length; c++) if (r.n[c] > 0) expect(r.iz[c] / (inp.nuIz[c] * r.n[c])).toBeCloseTo(1, 14);
      // Energy is fixed point per term (2^-32 of a birth weight x eV): closes to ~1e-9, not to rounding.
      expect(Math.abs(r.energy.residual) / (r.energy.born + r.energy.wallOut)).toBeLessThan(1e-8);
      let wf = 0, wr = 0;
      for (let c = 0; c < r.n.length; c++) { wf += r.wallFlux[c]; wr += r.wallReturn[c]; }
      expect(wr / wf).toBeCloseTo(0.5, 8);
      const again = await gk.solve(inp);
      expect(Array.from(again.n)).toEqual(Array.from(r.n));
      expect(Array.from(again.ionEnergy)).toEqual(Array.from(r.ionEnergy));
    }
    gk.destroy();
  });

  it("agrees with the CPU reference within the Monte Carlo error", async () => {
    const g = box(12, 12), N = 40000;
    const inp = { ...divertor(g, N), batches: 40 }; // 10 batches make the error of the error too large for a 144-cell check
    const cpu = solveKinetic(g, inp);
    const gk = new GpuKinetic(device, g, 4096);
    const t0 = performance.now();
    const gpu = await gk.solve({ ...inp, seed: 12 }); // another seed: independent of the CPU run (same seed: twins)
    const sec = (performance.now() - t0) / 1000;
    const tot = (r: typeof cpu, f: (c: number) => number) => { let s = 0; for (let c = 0; c < r.n.length; c++) s += f(c) * g.Rc[Math.floor(c / g.nZ)] * g.dR * g.dZ; return s; };
    const sig = Math.hypot(cpu.relErr.ionised, gpu.relErr.ionised);
    const rep = {
      ionised: [cpu.balance.ionised, gpu.balance.ionised], pumped: [cpu.balance.pumped, gpu.balance.pumped],
      loss: [cpu.balance.loss, gpu.balance.loss], sig,
      toIons: [cpu.energy.toIons, gpu.energy.toIons],
      mom: [tot(cpu, (c) => cpu.ionMomentum[c]), tot(gpu, (c) => gpu.ionMomentum[c])],
      cx: [tot(cpu, (c) => cpu.cx[c]), tot(gpu, (c) => gpu.cx[c])],
      segments: [cpu.segments, gpu.segments], gpuSegPerSec: gpu.segments / sec, sec,
    };
    console.log(JSON.stringify(rep));
    expect(Math.abs(gpu.balance.ionised / cpu.balance.ionised - 1)).toBeLessThan(4 * sig + 1e-3);
    for (const [a, b] of [rep.pumped, rep.loss, rep.toIons, rep.cx, rep.mom, rep.segments]) expect(Math.abs(b / a - 1)).toBeLessThan(0.03);
    // Density cell by cell, in sigma: no cell more than 5 combined sigma off, and the spread is ~1.
    let worst = 0, chi2 = 0, m = 0;
    for (let c = 0; c < cpu.n.length; c++) {
      if (!(cpu.n[c] > 0) || !(cpu.relErr.n[c] > 0)) continue;
      const z = (gpu.n[c] - cpu.n[c]) / Math.hypot(cpu.relErr.n[c] * cpu.n[c], gpu.relErr.n[c] * gpu.n[c]);
      worst = Math.max(worst, Math.abs(z)); chi2 += z * z; m++;
    }
    console.log(JSON.stringify({ worstSigma: worst, chi2PerCell: chi2 / m, cells: m }));
    expect(worst).toBeLessThan(5);
    expect(chi2 / m).toBeGreaterThan(0.5); expect(chi2 / m).toBeLessThan(1.6);
    // Atom temperature and flow, density-weighted.
    const avg = (r: typeof cpu, f: Float64Array) => tot(r, (c) => f[c] * r.n[c]) / tot(r, (c) => r.n[c]);
    expect(avg(gpu, gpu.meanEnergy) / avg(cpu, cpu.meanEnergy)).toBeCloseTo(1, 1);
    expect(Math.abs(avg(gpu, gpu.meanVpar) / avg(cpu, cpu.meanVpar) - 1)).toBeLessThan(0.05);
    gk.destroy();
  }, 120_000);

  it("uniform source and absorber, reflecting walls: n = S / nu everywhere", async () => {
    const g = box(8, 8), S0 = 1e21, nu = 3e4, gk = new GpuKinetic(device, g, 8192);
    const r = await gk.solve({ S: fill(g, S0), sourceTemp: 3, nuIz: fill(g, nu), nuCx: fill(g, 1e4), Ti: fill(g, 3), mass: MD, histories: 80000, batches: 20 });
    let worst = 0;
    for (let c = 0; c < 64; c++) worst = Math.max(worst, Math.abs(r.n[c] / (S0 / nu) - 1) / Math.max(r.relErr.n[c], 1e-4));
    expect(worst).toBeLessThan(4.5);
    gk.destroy();
  });
});
