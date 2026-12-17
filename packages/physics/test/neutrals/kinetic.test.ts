/** Kinetic (Monte Carlo) atoms: exact ledger, analytic limits, and the diffusive model's answer in its own limit. */
import { describe, expect, it } from "vitest";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D } from "../../src/neutrals";
import { solveKinetic } from "../../src/neutrals/kinetic";
import { E_CHARGE } from "../../src/plasma/formulary";

const MD = 2 * 1.66053906660e-27;
const box = (nR: number, nZ: number, R0 = 1, R1 = 2, Z0 = -1, Z1 = 0) =>
  new NeutralGrid2D({ R0, R1, Z0, Z1, nR, nZ, wall: polygon([R0, R1, R1, R0], [Z0, Z0, Z1, Z1]) });
const fill = (g: NeutralGrid2D, x: number) => new Float64Array(g.nR * g.nZ).fill(x);

describe("kinetic atoms (Monte Carlo)", () => {
  it("closes its particle ledger to rounding, with pumping, CX, ionisation and roulette all active", () => {
    const g = box(10, 10), S = fill(g, 0);
    S[5 * g.nZ + 2] = 1e20;
    const r = solveKinetic(g, {
      S, sourceTemp: 3, nuIz: fill(g, 2e3), nuCx: fill(g, 5e4), kLoss: fill(g, 1e2), Ti: fill(g, 5), mass: MD, histories: 4000,
      albedo: (_R, Z) => (Z < -0.95 ? 0.5 : 1), wall: { kind: "thermal", temp: 0.05 },
    });
    const B = r.balance;
    expect(Math.abs(B.residual) / B.source).toBeLessThan(1e-12);
    expect(B.ionised).toBeGreaterThan(0); expect(B.pumped).toBeGreaterThan(0); expect(B.loss).toBeGreaterThan(0);
    expect(B.truncated).toBe(0);
    // Roulette is unbiased: its net is small against the source.
    expect(Math.abs(B.roulette) / B.source).toBeLessThan(0.05);
    // Atom energy: born + re-emitted = to ions + into walls + kLoss + roulette + truncated, to rounding.
    const E = r.energy;
    expect(Math.abs(E.residual) / (E.born + E.wallOut)).toBeLessThan(1e-12);
    expect(E.wallIn).toBeGreaterThan(0); expect(E.wallOut).toBeGreaterThan(0);
  });

  it("cutoff mode (no roulette): ledger exact to the cutoff, ionisation = nu_iz n cell by cell, wall return split", () => {
    const g = box(10, 10), S = fill(g, 0);
    S[5 * g.nZ + 2] = 1e20;
    const nuIz = fill(g, 0);
    for (let c = 0; c < nuIz.length; c++) nuIz[c] = 1e3 * (1 + (c % 7));
    const r = solveKinetic(g, {
      S, sourceTemp: 3, nuIz, nuCx: fill(g, 5e4), Ti: fill(g, 5), mass: MD, histories: 1000, rouletteBelow: 0,
      albedo: (_R, Z) => (Z < -0.95 ? 0.5 : 0.9), returnFraction: () => 0.25, wall: { kind: "thermal", temp: 0.05 },
    });
    const B = r.balance;
    expect(B.roulette).toBe(0);
    expect(B.truncated / B.source).toBeLessThan(1e-8);
    expect(Math.abs(B.residual) / B.source).toBeLessThan(1e-12);
    for (let c = 0; c < nuIz.length; c++) if (r.n[c] > 0) expect(r.iz[c] / (nuIz[c] * r.n[c])).toBeCloseTo(1, 12);
    let wf = 0, wr = 0;
    for (let c = 0; c < nuIz.length; c++) { wf += r.wallFlux[c]; wr += r.wallReturn[c]; }
    expect(wr / wf).toBeCloseTo(0.25, 12);
  });

  it("uniform source, uniform absorber, reflecting walls: n = S / nu everywhere", () => {
    const g = box(8, 8), S0 = 1e21, nu = 3e4;
    const r = solveKinetic(g, { S: fill(g, S0), sourceTemp: 3, nuIz: fill(g, nu), nuCx: fill(g, 1e4), Ti: fill(g, 3), mass: MD, histories: 20000 });
    let worst = 0;
    for (let c = 0; c < g.nR * g.nZ; c++) worst = Math.max(worst, Math.abs(r.n[c] / (S0 / nu) - 1) / Math.max(r.relErr.n[c], 1e-3));
    expect(worst).toBeLessThan(4.5); // within 4.5 sigma in every one of 64 cells
    expect((r.balance.ionised + r.balance.roulette) / r.balance.source).toBeCloseTo(1, 10); // roulette: unbiased, not exact
    // CX with T_i = T_n leaves the atoms Maxwellian at 3 eV: mean energy 3/2 T.
    let e = 0, v = 0;
    for (let c = 0; c < g.nR * g.nZ; c++) { e += r.meanEnergy[c] * r.n[c]; v += r.n[c]; }
    expect(e / v).toBeGreaterThan(4.3); expect(e / v).toBeLessThan(4.7);
  });

  it("collisional limit (mfp << cell << diffusion length) reproduces the diffusive model", () => {
    const g = box(24, 24, 1, 1.6, -0.6, 0), T = 3, nuCx = 1e7, k = 2e3;
    const vth2 = (T * E_CHARGE) / MD, D = vth2 / nuCx; // D 14 m^2/s, L = sqrt(D/k) 8.5 cm, cell 2.5 cm, mfp 1.2 mm
    const S = fill(g, 0), src = 12 * g.nZ + 12;
    S[src] = 1e22;
    const fluid = g.solve({ D: fill(g, D), k: fill(g, k), S, vbar: Math.sqrt((8 * vth2) / Math.PI) });
    const mc = solveKinetic(g, { S, sourceTemp: T, nuIz: fill(g, k), nuCx: fill(g, nuCx), Ti: fill(g, T), mass: MD, histories: 800, seed: 7 });
    // Rings at Chebyshev distance 1..6 cells from the source (two diffusion lengths): MC over fluid, ring-averaged.
    // (Single cells scatter by their ~4% MC error; ring averages show any systematic difference, e.g. in D.)
    for (let d = 1; d <= 6; d++) {
      let a = 0, f = 0, e2 = 0, m = 0;
      for (let i = 12 - d; i <= 12 + d; i++) for (let j = 12 - d; j <= 12 + d; j++) {
        if (Math.max(Math.abs(i - 12), Math.abs(j - 12)) !== d) continue;
        const c = i * g.nZ + j; a += mc.n[c]; f += fluid.n[c]; e2 += (mc.relErr.n[c] * mc.n[c]) ** 2; m++;
      }
      expect(Math.abs(a / f - 1)).toBeLessThan(0.03 + (3 * Math.sqrt(e2)) / a); // fluid FV error + 3 sigma
    }
    expect((mc.balance.ionised + mc.balance.roulette) / mc.balance.source).toBeCloseTo(fluid.balance.loss / fluid.balance.source, 6);
  });

  it("a box with no plasma pumps everything it is given", () => {
    const g = box(6, 6), S = fill(g, 0);
    S[3 * g.nZ + 3] = 1e19;
    const r = solveKinetic(g, { S, sourceTemp: 0.05, nuIz: fill(g, 0), nuCx: fill(g, 0), Ti: fill(g, 0.05), mass: MD, histories: 2000, albedo: (R) => (R > 1.95 ? 0.9 : 1), wall: { kind: "thermal", temp: 0.025 } });
    expect(r.balance.pumped / r.balance.source).toBeGreaterThan(0.95);
    expect(Math.abs(r.balance.residual) / r.balance.source).toBeLessThan(1e-12);
    let onPump = 0;
    for (let i = 0; i < g.nR; i++) for (let j = 0; j < g.nZ; j++) if (g.Rc[i] > 1.9) onPump += r.wallFlux[i * g.nZ + j];
    expect(onPump / r.balance.pumped).toBeCloseTo(1, 10);
  });

  it("CX against hot ions heats the atoms and cools the ions by the same energy", () => {
    const g = box(6, 6), S = fill(g, 1e20), Ti = 20;
    const r = solveKinetic(g, { S, sourceTemp: 3, nuIz: fill(g, 1e3), nuCx: fill(g, 1e5), Ti: fill(g, Ti), mass: MD, histories: 3000 });
    let e = 0, v = 0, q = 0, ion = 0;
    for (let c = 0; c < g.nR * g.nZ; c++) {
      const vol = g.Rc[Math.floor(c / g.nZ)] * g.dR * g.dZ;
      e += r.meanEnergy[c] * r.n[c]; v += r.n[c]; q += r.ionEnergy[c] * vol; ion += r.iz[c] * vol;
    }
    // 100 CX per ionisation: the atoms equilibrate at T_i (mean energy 3/2 T_i).
    expect(e / v).toBeGreaterThan(1.5 * Ti * 0.95); expect(e / v).toBeLessThan(1.5 * Ti * 1.05);
    // Ions get back 3/2 T_n per ionised atom: q = (born at 3 eV, heated to T_i by CX, then ionised) = 3/2*3 eV - nothing
    // net from ions... per ionised atom the ions lose (3/2 T_i - 3/2 T_s) by CX and regain 3/2 T_i at ionisation.
    expect(q / (ion * E_CHARGE)).toBeGreaterThan(1.5 * 3 * 0.9); expect(q / (ion * E_CHARGE)).toBeLessThan(1.5 * 3 * 1.1);
  });
});
