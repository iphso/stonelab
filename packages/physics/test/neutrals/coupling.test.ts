import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates, MolecularRates } from "../../src/atomic";
import { balanceProblems, Leg1D } from "../../src/edge";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D, TubeNeutralCoupling } from "../../src/neutrals";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const H = new HydrogenRates(JSON.parse(readFileSync(fx("../plasma/fixtures/rates_deuterium.json"), "utf8")));
const mol = new MolecularRates(JSON.parse(readFileSync(fx("../plasma/fixtures/amjuel_h2.json"), "utf8")));

describe("tube <-> 2-D neutral coupling", () => {
  // Box vessel R 1..2, Z -1..0 on 5 cm cells. A 20 m tube descends to the floor at a shallow pitch,
  // running its last metres within 1 mm of the wall (inside the half-cell next to it): ARC-like.
  const grid = new NeutralGrid2D({ R0: 1, R1: 2, Z0: -1, Z1: 0, nR: 20, nZ: 20, wall: polygon([1, 2, 2, 1], [-1, -1, 0, 0]) });
  const L = 20;
  const path = (s: number) => ({ R: 1.3 + 0.4 * (s / L), Z: s < L - 4 ? -0.2 - 0.79 * (s / (L - 4)) : -0.99 - 0.0099 * ((s - (L - 4)) / 4) });
  const make = () => {
    const leg = new Leg1D({ length: L, nCells: 50, qUpstream: 2e8, nUpstream: 3e19, hydrogen: H });
    leg.solve({ maxSteps: 6000 });
    return { leg, path, B: () => 2, dPsi: 1e-3 };
  };

  it("maps every tube cell into the vessel and keeps the global particle count with molecules", () => {
    const t = make();
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, molecules: { rates: mol, fraction: 1, wallRecombination: 1 } });
    expect(cpl.unmapped).toBe(0);
    let r;
    for (let it = 0; it < 5; it++) r = cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); });
    const A_t = t.dPsi / t.B();
    // All recycled flux enters the 2-D model (none dropped at the wall).
    expect(r!.recycled / (0.99 * r!.targetFluxes[0])).toBeCloseTo(1, 9);
    expect(A_t).toBeGreaterThan(0);
    // Each 2-D solve conserves its own particles (sources = volumetric loss + wall).
    expect(Math.abs(r!.neutral.balance.residual)).toBeLessThan(1e-8);
    expect(Math.abs(r!.molecules!.neutral.balance.residual)).toBeLessThan(1e-8);
    // Molecules: everything from the target goes into the 2-D molecule field.
    expect(r!.molecules!.fromTarget / (0.5 * r!.recycled)).toBeCloseTo(1, 9);
    // Molecule destruction releases nuclei: atoms + ions = 2 per destroyed molecule.
    const m = r!.molecules!;
    expect((m.atomsReleased + m.ionsMade) / (2 * m.destroyed)).toBeCloseTo(1, 9);
    // Plasma in the tube actually saw molecules near the target.
    const md = t.leg.p.molecules!.density;
    expect(md[md.length - 1]).toBeGreaterThan(1e12);
  });

  it("exchange mode: tubes keep their recycling, the 2-D field gets exactly what leaks out", () => {
    const t = { ...make(), width: () => 0.01 };
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, exchange: true });
    let r;
    for (let it = 0; it < 4; it++) r = cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); });
    const n2 = r!.neutral;
    // 2-D source is exactly the tube outflow; it is absorbed by the tube (inflow), the core and walls.
    expect(n2.balance.source / r!.exchangeOut!).toBeCloseTo(1, 9);
    expect(Math.abs(n2.balance.residual)).toBeLessThan(1e-8);
    expect(r!.exchangeIn!).toBeLessThan(r!.exchangeOut!);
    expect(r!.exchangeIn!).toBeGreaterThan(0);
    // The tube's own particle balance (recycling, ionisation, sideways exchange) closes.
    const d = t.leg.diagnostics();
    expect(Math.abs(d.particleResidual)).toBeLessThan(1e-4);
    expect(d.neutralEscaped).toBeGreaterThan(0);
    // Pinned coupling is not used in exchange mode.
    expect(t.leg.p.neutralPin).toBeUndefined();
  });

  it("exchange mode with molecules: D2 from the target enters the 2-D field, the tube recycles the rest as atoms", () => {
    const t = { ...make(), width: () => 0.01 };
    const fM = 0.8;
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, exchange: true, molecules: { rates: mol, fraction: fM, wallRecombination: 1 } });
    // The tube's own atom recycling is cut to R (1 - f).
    expect(t.leg.p.recycling).toBeCloseTo(0.99 * (1 - fM), 12);
    let r;
    for (let it = 0; it < 4; it++) r = cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); });
    const m = r!.molecules!;
    // Molecules launched = f/2 of the recycled target flux (the tube's diagnostics, recycling 0.99).
    expect(m.fromTarget / (0.5 * fM * 0.99 * r!.targetFluxes[0])).toBeCloseTo(1, 6);
    // The molecule field closes: target + wall sources = destroyed by tubes + background + pumped (wall).
    expect(Math.abs(m.neutral.balance.residual)).toBeLessThan(1e-8);
    expect((m.destroyed + m.backgroundDestroyed + m.pumped) / (m.fromTarget + m.fromWall)).toBeCloseTo(1, 6);
    // Atoms released by tube-destroyed molecules go to the tube, not the 2-D atom source: 2-D atom source is
    // exactly the exchange outflow.
    expect(r!.neutral.balance.source / r!.exchangeOut!).toBeCloseTo(1, 9);
    // The tube saw molecules near its target.
    const md = t.leg.p.molecules!.density;
    expect(md[md.length - 1]).toBeGreaterThan(1e12);
  });

  it("Anderson mixing reaches a smaller fixed-point residual than relaxed Picard in the same iterations", () => {
    const run = (anderson: number) => {
      const mk = (q: number, dR: number) => {
        const leg = new Leg1D({ length: L, nCells: 50, qUpstream: q, nUpstream: 3e19, hydrogen: H });
        leg.solve({ maxSteps: 6000 });
        return { leg, path: (s: number) => ({ R: path(s).R + dR, Z: path(s).Z }), B: () => 2, dPsi: 1e-3, width: () => 0.01 };
      };
      const cpl = new TubeNeutralCoupling(grid, [mk(2e8, 0), mk(5e7, 0.001)], { backgroundLoss: () => 50, relax: 0.3, exchange: true, anderson });
      let r;
      for (let it = 0; it < 10; it++) r = cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); });
      return r!.residual!;
    };
    const picard = run(0), aa = run(4);
    expect(Number.isFinite(aa)).toBe(true);
    expect(aa).toBeLessThan(picard);
  });

  it("regridTubes rezones the tubes mid-coupling and carries the backgrounds over", () => {
    const mk = (q: number, dR: number) => {
      // fuel-only: the two-sided pin's upstream energy sink (flagged by balanceProblems) is not under test
      const leg = new Leg1D({ length: L, nCells: 50, qUpstream: q, nUpstream: 3e19, hydrogen: H, upstreamPin: "fuel-only" });
      leg.solve({ maxSteps: 6000 });
      return { leg, path: (s: number) => ({ R: path(s).R + dR, Z: path(s).Z }), B: () => 2, dPsi: 1e-3, width: () => 0.01 };
    };
    const a = mk(2e8, 0), b = mk(5e7, 0.001);
    const cpl = new TubeNeutralCoupling(grid, [a, b], { backgroundLoss: () => 50, relax: 0.5, exchange: true, anderson: 3 });
    for (let it = 0; it < 3; it++) cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); });
    const before = (a.leg.p.neutralEscape!.background as Float64Array).reduce((x, y, i) => x + y * a.leg.ds[i], 0);
    expect(cpl.regridTubes(0)).toBeGreaterThan(0);
    const bg = a.leg.p.neutralEscape!.background as Float64Array;
    expect(bg.every((x) => Number.isFinite(x) && x > 0)).toBe(true);
    // the background profile is interpolated, not reset: its line integral barely changes
    const after = bg.reduce((x, y, i) => x + y * a.leg.ds[i], 0);
    expect(Math.abs(after / before - 1)).toBeLessThan(0.1);
    let r;
    for (let it = 0; it < 3; it++) r = cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); });
    expect(Number.isFinite(r!.residual!)).toBe(true);
    for (const t of [a, b]) expect(balanceProblems(t.leg.diagnostics())).toEqual([]);
  });
});
