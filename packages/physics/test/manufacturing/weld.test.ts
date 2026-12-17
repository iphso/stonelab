import { describe, expect, it } from "vitest";
import { HIPS_HEAL, healRate, healed, landing, landingTable } from "../../src/manufacturing/fdm/weld.js";
import { solveThermal } from "../../src/manufacturing/fdm/thermal.js";
import { breakLamina, PLA_BREAK } from "../../src/manufacturing/fdm/failure.js";
import type { Deposit } from "../../src/manufacturing/fdm/deposit.js";

const quiet = { ...HIPS_HEAL, emissivity: 0 };
const base = { Tm: 249, Tsub: 117.6, Tinf: 59.4, h: 0.25e-3, hconv: 10 };

describe("weld healing", () => {
  it("isothermal: J is time over the shift factor, D its fourth root", () => {
    const r = landing(quiet, { Tm: 150, Tsub: 150, Tinf: 150, h: 0.25e-3, hconv: 0 });
    expect(r.J / (r.above * healRate(quiet, 150))).toBeCloseTo(1, 9);
    expect(healed(quiet, quiet.tRef / 16)).toBeCloseTo(0.5, 12);
    expect(healRate(quiet, quiet.Tg)).toBe(0);
  });
  it("two equal half-spaces meet at the mean temperature", () => {
    const r = landing(quiet, { Tm: 250, Tsub: 90, Tinf: 90, h: 2e-3, hconv: 0, cells: 128, dt0: 1e-5 });
    expect(r.peak).toBeGreaterThan(169.5); expect(r.peak).toBeLessThan(170.5);
  });
  it("converged in cells and first step", () => {
    for (const Tsub of [60, 117.6]) {
      const J0 = landing(HIPS_HEAL, { ...base, Tm: 201.4, Tsub }).J, J1 = landing(HIPS_HEAL, { ...base, Tm: 201.4, Tsub, cells: 64 }).J, J2 = landing(HIPS_HEAL, { ...base, Tm: 201.4, Tsub, dt0: 5e-5 }).J;
      expect(Math.abs(J1 / J0 - 1)).toBeLessThan(0.005); expect(Math.abs(J2 / J0 - 1)).toBeLessThan(0.005);
    }
  });
  it("reproduces the Coogan calibration (condition 12: 0.61, condition 14: 0.22)", () => {
    expect(healed(HIPS_HEAL, landing(HIPS_HEAL, { Tm: 201.4, Tsub: 66.7, Tinf: 50.3, h: 0.25e-3, hconv: 10, side: 0.5e-3 }).J)).toBeCloseTo(0.61, 2);
    expect(healed(HIPS_HEAL, landing(HIPS_HEAL, { Tm: 180.4, Tsub: 58.6, Tinf: 42.8, h: 0.25e-3, hconv: 10, side: 0.5e-3 }).J)).toBeCloseTo(0.22, 2);
  });
  it("table interpolates the landing model", () => {
    const f = landingTable(HIPS_HEAL, { Tm: 201.4, Tinf: 50.3, h: 0.25e-3, hconv: 10 }, 50.3, 201.4, 2);
    const J = landing(HIPS_HEAL, { Tm: 201.4, Tsub: 75, Tinf: 50.3, h: 0.25e-3, hconv: 10 }).J;
    expect(Math.abs(healed(HIPS_HEAL, f(75)) / healed(HIPS_HEAL, J) - 1)).toBeLessThan(0.01);
  });
  it("the thermal solve records what a later bead landed on", () => {
    const n = 2, d: Deposit = { grid: { nx: 1, ny: 1, nz: 2, h: 0.25e-3, origin: [0, 0, 0] }, phi: new Float32Array(n).fill(1), tFirst: Float64Array.from([0, 5]), tLast: Float64Array.from([0, 5]), bead: Int32Array.from([0, 1]), orient: new Float32Array(6 * n), T: new Float32Array(n).fill(210), audit: { commanded: 0, placed: 0, outside: 0, overlap: 0, overfill: 0 } };
    let before = NaN;
    const s = solveThermal(d, { material: { k: 0.2, rho: 1240, cp: 1800, emissivity: 0.9 }, Tinf: 25, h: 20, bed: { T: 60, hc: 500 }, dt: 0.05, tEnd: 6, onStep: (t, st) => { if (Math.abs(t - 4.95) < 1e-9) before = st.T[0]!; } });
    expect(s.landing[2][1]).toBeGreaterThan(25); expect(s.landing[2][1]).toBeLessThan(210);
    expect(Math.abs(s.landing[2][1]! - before)).toBeLessThan(2); // one step of cooling apart
    expect(Number.isNaN(s.landing[2][0]!)).toBe(true);
  });
  it("healing scales weld strength, and fracture energy as its square", () => {
    const a = breakLamina(PLA_BREAK, 0.1, 1), b = breakLamina(PLA_BREAK, 0.1, 1, [0.5, 0.25]);
    expect(b.T[2] / a.T[2]).toBeCloseTo(0.25, 9); expect(b.Gc[2] / a.Gc[2]).toBeCloseTo(0.0625, 9);
    expect(b.T[1] / a.T[1]).toBeCloseTo(0.5, 9); expect(b.T[0]).toBeCloseTo(a.T[0], 9); expect(b.E).toEqual(a.E);
  });
});
