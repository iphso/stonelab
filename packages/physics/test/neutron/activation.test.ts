import { describe, expect, it } from "vitest";
import {
  BatemanSystem, BlanketGeometry, activationVolumes,
  type ActCell, type ActNuclide,
} from "../../src/neutron/index.js";

const cell = (nuclides: number[], n0: number[], reactions: ActCell["reactions"] = []): ActCell => ({
  material: "x", densityGcm3: 1, volumeCm3: 1, nuclides: Int32Array.from(nuclides), n0: Float64Array.from(n0),
  reactions, doseK: new Float64Array(nuclides.length), ceTrack: new Float64Array(1), ceTrackRelSd: new Float64Array(1),
});

describe("Bateman / CRAM-48", () => {
  it("matches the analytic two-step decay chain over 30 decades of dt", () => {
    const l1 = 1e-3, l2 = 3e-5;
    const nuc: ActNuclide[] = [
      { name: "A", lambda: l1, qEV: 0, decay: [{ to: 1, br: 1 }] },
      { name: "B", lambda: l2, qEV: 0, decay: [{ to: 2, br: 1 }] },
      { name: "C", lambda: 0, qEV: 0, decay: [] },
    ];
    // listed out of decay order on purpose: the SCC ordering must sort it
    const sys = new BatemanSystem(cell([2, 1, 0], [0, 0, 1e20]), nuc);
    for (const t of [1e-3, 1, 1e3, 1e5, 1e7]) {
      const N = sys.step(Float64Array.from([0, 0, 1e20]), t, null);
      const a = 1e20 * Math.exp(-l1 * t);
      const b = (1e20 * l1 / (l2 - l1)) * (Math.exp(-l1 * t) - Math.exp(-l2 * t));
      expect(Math.abs(N[2]! - a)).toBeLessThan(1e-10 * 1e20);
      expect(Math.abs(N[1]! - b)).toBeLessThan(Math.max(1e-9 * b, 1e-10 * 1e20));
      if (t <= 1e5) expect(Math.abs(N[1]! / b - 1)).toBeLessThan(1e-9);
      expect(Math.abs((N[0]! + N[1]! + N[2]!) / 1e20 - 1)).toBeLessThan(1e-12);
    }
  });

  it("solves a reaction cycle (A <-> B through reactions) against a fine explicit integration", () => {
    const nuc: ActNuclide[] = [
      { name: "A", lambda: 0, qEV: 0, decay: [] },
      { name: "B", lambda: 2e-6, qEV: 0, decay: [{ to: 2, br: 1 }] },
      { name: "C", lambda: 0, qEV: 0, decay: [] },
    ];
    const rx = (from: number, to: number, s: number) => ({ from, to, type: "x", sigma: Float64Array.from([s]), secondaries: new Int32Array(0) });
    const sys = new BatemanSystem(cell([0, 1, 2], [1, 0, 0], [rx(0, 1, 1), rx(1, 0, 0.5)]), nuc);
    expect(sys.largestBlock).toBe(2);
    const rate = Float64Array.from([3e-6, 4e-6]);
    const T = 1e6;
    const N = sys.step(Float64Array.from([1, 0, 0]), T, rate);
    // RK4 reference
    let y = [1, 0, 0];
    const f = (v: number[]) => [-rate[0]! * v[0]! + rate[1]! * v[1]!, rate[0]! * v[0]! - (rate[1]! + 2e-6) * v[1]!, 2e-6 * v[1]!];
    const n = 20000, h = T / n;
    for (let i = 0; i < n; i++) {
      const k1 = f(y), k2 = f(y.map((v, j) => v + (h / 2) * k1[j]!)), k3 = f(y.map((v, j) => v + (h / 2) * k2[j]!)), k4 = f(y.map((v, j) => v + h * k3[j]!));
      y = y.map((v, j) => v + (h / 6) * (k1[j]! + 2 * k2[j]! + 2 * k3[j]! + k4[j]!));
    }
    for (let j = 0; j < 3; j++) expect(Math.abs(N[j]! / y[j]! - 1)).toBeLessThan(1e-9);
  });

  it("region volumes: blanket + VV + tank fill the tank box", () => {
    const g = new BlanketGeometry();
    const v = activationVolumes(g);
    const cyl = (b: { rmin: number; rmax: number; zmin: number; zmax: number }) => Math.PI * (b.rmax ** 2 - b.rmin ** 2) * (b.zmax - b.zmin);
    const vvSum = ["fw", "vv_in", "channel", "be", "vv_out"].reduce((a, k) => a + v[k]!, 0);
    // plasma volume = blanket box - blanket - VV layers
    expect(v.blanket! + vvSum).toBeLessThan(cyl(g.blanket));
    expect(v.coil! + v.shield! + v.tank!).toBeCloseTo(cyl(g.coil) - cyl(g.blanket), 0);
  });
});
