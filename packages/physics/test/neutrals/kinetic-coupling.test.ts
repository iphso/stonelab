/** Kinetic atoms coupled to a flux tube (TubeNeutralCoupling kinetic mode): the hand-off is exact, the iteration has a
 * deterministic fixed point (fixed seed), and the tube receives the atoms' own temperature and parallel velocity. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D } from "../../src/edge";
import { polygon } from "../../src/numeric";
import { NeutralGrid2D, TubeNeutralCoupling } from "../../src/neutrals";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const H = new HydrogenRates(JSON.parse(readFileSync(fx("../plasma/fixtures/rates_deuterium.json"), "utf8")));

describe("kinetic atoms coupled to a tube", () => {
  const grid = new NeutralGrid2D({ R0: 1, R1: 2, Z0: -1, Z1: 0, nR: 20, nZ: 20, wall: polygon([1, 2, 2, 1], [-1, -1, 0, 0]) });
  const L = 20;
  const path = (s: number) => ({ R: 1.3 + 0.4 * (s / L), Z: -0.2 - 0.75 * (s / L) });
  const make = () => {
    const leg = new Leg1D({ length: L, nCells: 50, qUpstream: 2e8, nUpstream: 3e19, hydrogen: H, twoTemperature: true, sheathModel: "kinetic" });
    leg.solve({ maxSteps: 6000 });
    return { leg, path, B: () => 2, dPsi: 1e-3 };
  };
  const run = (iters: number, seed = 1) => {
    const t = make();
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, kinetic: { histories: 1500, seed } });
    const rs = [];
    for (let it = 0; it < iters; it++) rs.push(cpl.step((tt) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); }));
    return { t, cpl, rs };
  };

  it("rejects exchange mode", () => {
    expect(() => new TubeNeutralCoupling(grid, [{ ...make(), width: () => 0.01 }], { exchange: true, kinetic: { histories: 10 } })).toThrow(/pinned/);
  });

  it("hands off exactly, converges to a deterministic fixed point, and gives the tube kinetic T_n and v_par", () => {
    const { t, cpl, rs } = run(16);
    const r = rs[rs.length - 1], ks = cpl.lastKinetic!;
    // Every recycled atom enters the Monte Carlo; its particle ledger closes to the cutoff.
    expect(r.recycled / (0.99 * r.targetFluxes[0])).toBeCloseTo(1, 9);
    expect(Math.abs(r.neutral.balance.residual) / r.neutral.balance.source).toBeLessThan(1e-12);
    expect(ks.balance.truncated / ks.balance.source).toBeLessThan(1e-10);
    expect(Math.abs(ks.energy.residual) / (ks.energy.born + ks.energy.wallOut)).toBeLessThan(1e-12);
    // Fixed seed: the coupled iteration falls geometrically like the fluid one, to a floor of ~1e-3 at 1500 histories
    // (flights that switch between collision and face crossing as the plasma moves make the sampled map piecewise).
    const best = Math.min(...rs.slice(-5).map((x) => x.residual!));
    expect(best).toBeLessThan(2e-3);
    expect(best).toBeLessThan(1e-3 * rs[2].residual!);
    // At the fixed point the tube's ionisation is the Monte Carlo's (same n, same rates, exact mapping).
    expect(r.ionisedTubes / ks.balance.ionised).toBeCloseTo(1, 2);
    // The tube now sees the atoms' own temperature: CX with hot ions heats them well above the 3 eV birth energy
    // upstream, and they carry parallel momentum.
    const pin = t.leg.p.neutralPin!;
    const Tmax = Math.max(...pin.temp!), vmax = Math.max(...Array.from(pin.vpar!, Math.abs));
    expect(Tmax).toBeGreaterThan(5);
    expect(vmax).toBeGreaterThan(100);
    // Deterministic: the same seed reproduces the same state.
    const again = run(3), first = run(3);
    expect(Array.from(again.t.leg.u)).toEqual(Array.from(first.t.leg.u));
  }, 300_000);
});
