import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates, MolecularRates } from "../../src/atomic";
import { Leg1D } from "../../src/edge";
import { polygon } from "../../src/numeric";
import { D_ON_W_NORMAL, NeutralGrid2D, recyclingSplit, reflectionAt, TubeNeutralCoupling } from "../../src/neutrals";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const H = new HydrogenRates(JSON.parse(readFileSync(fx("../plasma/fixtures/rates_deuterium.json"), "utf8")));
const mol = new MolecularRates(JSON.parse(readFileSync(fx("../plasma/fixtures/amjuel_h2.json"), "utf8")));

describe("reflection coefficients", () => {
  it("reproduces the table points, interpolates in log E, holds the ends", () => {
    D_ON_W_NORMAL.E.forEach((E, k) => {
      expect(reflectionAt(D_ON_W_NORMAL, E).rN).toBeCloseTo(D_ON_W_NORMAL.rN[k], 12);
      expect(reflectionAt(D_ON_W_NORMAL, E).rE).toBeCloseTo(D_ON_W_NORMAL.rE[k], 12);
    });
    // Geometric midpoint of the 200 and 500 eV points is the arithmetic mean of their coefficients.
    expect(reflectionAt(D_ON_W_NORMAL, Math.sqrt(200 * 500)).rN).toBeCloseTo(0.5 * (0.61 + 0.56), 12);
    expect(reflectionAt(D_ON_W_NORMAL, 0.5).rN).toBe(D_ON_W_NORMAL.rN[0]);
    expect(reflectionAt(D_ON_W_NORMAL, 1e5).rN).toBe(D_ON_W_NORMAL.rN.at(-1));
    // Physical ordering: R_E < R_N everywhere, both falling with energy.
    for (let E = 3; E < 3000; E *= 1.3) {
      const a = reflectionAt(D_ON_W_NORMAL, E), b = reflectionAt(D_ON_W_NORMAL, E * 1.3);
      expect(a.rE).toBeLessThan(a.rN);
      expect(b.rN).toBeLessThanOrEqual(a.rN);
    }
  });

  it("splits recycling by R_N and caps the reflected atoms at T_i", () => {
    const x = recyclingSplit(D_ON_W_NORMAL, 20, 30, 3); // E0 = 120 eV
    expect(x.E0).toBe(120);
    expect(x.fMol).toBeCloseTo(1 - x.rN, 12);
    // 2/3 (R_E/R_N) E0 ~ 53 eV > T_i = 30: capped, then mixed with Franck-Condon atoms by number.
    expect(x.atomTemp).toBeCloseTo(x.rN * 30 + (1 - x.rN) * 3, 12);
    // Cold target: the reflected atoms are below the Franck-Condon energy; floored at it.
    expect(recyclingSplit(D_ON_W_NORMAL, 0.3, 0.3, 3).atomTemp).toBeCloseTo(3, 12);
  });
});

describe("Leg1D atomEnergyTemp", () => {
  it("equal to neutralTemp is exactly the default; hotter atoms change the plasma but not the side escape velocity", () => {
    const base = { length: 20, nCells: 40, qUpstream: 2e8, nUpstream: 3e19, hydrogen: H, neutralEscape: { width: () => 0.01, background: 0 } };
    const a = new Leg1D(base), b = new Leg1D({ ...base, atomEnergyTemp: 3 }), c = new Leg1D({ ...base, atomEnergyTemp: 30 });
    a.solve({ maxSteps: 4000 });
    b.u.set(a.u); c.u.set(a.u);
    const ra = new Float64Array(a.u.length), rb = new Float64Array(a.u.length), rc = new Float64Array(a.u.length);
    a.rhs(a.u, ra); b.rhs(b.u, rb); c.rhs(c.u, rc);
    expect(Array.from(rb)).toEqual(Array.from(ra));
    expect(Array.from(rc)).not.toEqual(Array.from(ra));
    // Escape stays at v_n(neutralTemp): the escaped flux of the same state is identical.
    expect(c.diagnostics().neutralEscaped).toBeCloseTo(a.diagnostics().neutralEscaped, 6);
    expect(c.diagnostics().neutralTemp).toBe(30);
  });
});

describe("coupling with reflection recycling", () => {
  // The coupling.test.ts fixture: box vessel, a 20 m tube grazing the floor.
  const grid = new NeutralGrid2D({ R0: 1, R1: 2, Z0: -1, Z1: 0, nR: 20, nZ: 20, wall: polygon([1, 2, 2, 1], [-1, -1, 0, 0]) });
  const L = 20;
  const path = (s: number) => ({ R: 1.3 + 0.4 * (s / L), Z: s < L - 4 ? -0.2 - 0.79 * (s / (L - 4)) : -0.99 - 0.0099 * ((s - (L - 4)) / 4) });
  const make = () => {
    const leg = new Leg1D({ length: L, nCells: 50, qUpstream: 2e8, nUpstream: 3e19, hydrogen: H });
    leg.solve({ maxSteps: 6000 });
    return { leg, path, B: () => 2, dPsi: 1e-3, width: () => 0.01 };
  };
  const solve = (tt: { leg: Leg1D }) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); };

  it("split: per-tube D2 share relaxes to 1 - R_N(E0); tube atoms + 2 D2 = R target; lag shrinks", () => {
    const t = make();
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, exchange: true, molecules: { rates: mol, fraction: 1, wallRecombination: 1 }, reflection: { table: D_ON_W_NORMAL, split: true } });
    const lag0 = cpl.reflectionLag()!;
    let r;
    for (let it = 0; it < 8; it++) r = cpl.step(solve);
    const f = cpl.recyclingInUse().fMol[0], d = t.leg.diagnostics();
    const now = recyclingSplit(D_ON_W_NORMAL, d.targetTemp, d.targetIonTemp, 3).fMol;
    expect(f).toBeGreaterThan(0.1); expect(f).toBeLessThan(0.6);
    // The tube keeps R (1 - f) as atoms; the 2-D field got f/2 molecules per recycled ion (the solve before the plasma step).
    expect(t.leg.p.recycling).toBeCloseTo(0.99 * (1 - f), 12);
    expect(r!.molecules!.fromTarget / (0.5 * f * 0.99 * r!.targetFluxes[0])).toBeCloseTo(1, 6);
    // Relaxation toward R_N now: the lag fell by ~2^8 from the fixed fraction 1 (the plasma moves too, so loosely).
    const lag = cpl.reflectionLag()!;
    expect(Math.abs(lag.fMol[0] - lag.fMol[1]) / lag.fMol[1]).toBeLessThan(0.05 * Math.abs(lag0.fMol[0] - lag0.fMol[1]) / lag0.fMol[1]);
    expect(Math.abs(f - now)).toBeLessThan(0.02);
  });

  it("atomEnergy: the tube's atoms run hot, the hand-off to the 2-D field stays exact", () => {
    const t = make();
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, exchange: true, reflection: { table: D_ON_W_NORMAL, atomEnergy: true } });
    let r;
    for (let it = 0; it < 4; it++) r = cpl.step(solve);
    expect(t.leg.p.neutralTemp).toBe(3);
    expect(t.leg.p.atomEnergyTemp!).toBeGreaterThan(3);
    expect(t.leg.p.recycling).toBe(0.99); // no split: atoms only
    // 2-D source is exactly what the tube's sides let out; the tube's particles close.
    expect(r!.neutral.balance.source / r!.exchangeOut!).toBeCloseTo(1, 9);
    expect(Math.abs(t.leg.diagnostics().particleResidual)).toBeLessThan(1e-4);
  });

  it("saveState / loadState carries the per-tube recycling", () => {
    const t = make();
    const opts = { backgroundLoss: () => 50, relax: 0.5, exchange: true, molecules: { rates: mol, fraction: 1, wallRecombination: 1 }, reflection: { table: D_ON_W_NORMAL, split: true, atomEnergy: true } };
    const cpl = new TubeNeutralCoupling(grid, [t], opts);
    for (let it = 0; it < 2; it++) cpl.step(solve);
    const st = cpl.saveState(), use = cpl.recyclingInUse();
    const t2 = make(); t2.leg.setFaces(t.leg.sf); t2.leg.u.set(t.leg.u);
    const cpl2 = new TubeNeutralCoupling(grid, [t2], opts);
    cpl2.loadState(st);
    expect(cpl2.recyclingInUse()).toEqual(use);
    expect(t2.leg.p.recycling).toBe(t.leg.p.recycling);
    expect(t2.leg.p.atomEnergyTemp).toBe(t.leg.p.atomEnergyTemp);
  });
});
