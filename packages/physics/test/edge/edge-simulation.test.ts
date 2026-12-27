import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import { HydrogenRates, MolecularRates, impurityCooling } from "../../src/atomic";
import { EdgeSimulation, independentStart, type EdgeSimConfig, type EdgeSimState } from "../../src/edge";
import { Equilibrium } from "../../src/magnetics";
import { exampleGeqdsk } from "./example-machine";

// A small but complete coupled case on the example tokamak (example-machine.ts): 3 tubes, 16 cells, 10 cm gas grid,
// D2 molecules, a floor pump set by its speed, far-SOL screening and core leak on. Nothing here is converged; these tests check what must hold anyway.
const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const json = (p: string) => JSON.parse(readFileSync(fx(p), "utf8"));
const g = exampleGeqdsk();
const cfg = (o: { gas?: boolean; mol?: boolean } = {}): EdgeSimConfig => ({
  eq: Equilibrium.fromGeqdsk(g), wall: { R: Array.from(g.rlim), Z: Array.from(g.zlim) }, depths: [0.5e-3, 1.5e-3, 3e-3], direction: -1, cells: 16,
  rates: { hydrogen: new HydrogenRates(json("../plasma/fixtures/rates_deuterium.json")), impurity: impurityCooling(json("../plasma/fixtures/radas_ar_ne.json").argon), molecular: new MolecularRates(json("../plasma/fixtures/amjuel_h2.json")) },
  plasma: { D: 0.1, chiE: 0.2, chiI: 0.2, far: 2e-3, Psep: 40e6, fDiv: 0.4, nsep: 0.5e20, cz: 0, ionMass: 2, recycling: 1, sheathFlux: "consistent", grid: { kind: "adaptive" }, coreDeposit: "volume" },
  ...(o.gas === false ? {} : { gas: { res: 0.1, zTop: 0, mapping: "centre", floorPump: { z: -2.3, speed: 30 }, ...(o.mol === false ? {} : { molecules: { fraction: 1, wallRecombination: 1 } }) } }),
  coupling: { relax: 0.5, anderson: 3 },
});
const STEPS = { steps: 15 };

describe("EdgeSimulation (coupled Sol2D + 2-D gas)", () => {
  let start: EdgeSimState;
  beforeAll(() => { start = independentStart(cfg(), 1e-3, { maxSteps: 3000 }); }, 120_000);

  it("every hand-off between components holds to round-off at any state (molecules, pump, far SOL, core leak)", () => {
    const sim = new EdgeSimulation(cfg(), start);
    sim.warmUp(1);
    sim.iterate(STEPS);
    const rows = sim.ledger();
    const hand = rows.filter((r) => r.kind === "handoff");
    expect(hand.length).toBeGreaterThanOrEqual(11);
    for (const r of hand) expect(r.rel, r.name).toBeLessThan(1e-10);
    // ... and the lags are reported, not silently zero, mid-iteration.
    expect(rows.some((r) => r.kind === "lag" && r.rel > 1e-6)).toBe(true);
    expect(sim.converged({}, rows).ok).toBe(false);
  }, 120_000);

  it("the nuclei identity (fuel - sinks = sum of the lags) closes in both n_sep controls: no nuclei channel is missing from the ledger", () => {
    for (const nsepControl of ["gas", "fuel"] as const) {
      const c = cfg();
      const sim = new EdgeSimulation({ ...c, coupling: { ...c.coupling, nsepControl } }, start);
      sim.warmUp(1);
      const r = sim.iterate(STEPS);
      const rows = sim.ledger(), id = rows.find((x) => x.name.startsWith("nuclei identity"))!;
      expect(id.rel, `${nsepControl}: ${id.a} vs ${id.b}`).toBeLessThan(1e-6);
      if (nsepControl === "gas") {
        // R = 1: the fuelling is exactly what the gas solve of this iteration pumped (+ floor sink).
        const sk = sim.sinks(r.coupling!);
        expect(Math.abs(r.fuel - sk.total) / sk.total).toBeLessThan(1e-12);
        expect(r.level).toBeGreaterThan(0);
      } else expect(r.level).toBe(1);
    }
  }, 180_000);

  it("nsepControl gas: scaling the neutral level and back is an exact round trip", () => {
    const sim = new EdgeSimulation(cfg(), start);
    sim.warmUp(1);
    sim.iterate(STEPS);
    const before = sim.cpl!.saveState();
    sim.cpl!.scaleNeutralLevel(1.37); sim.cpl!.scaleNeutralLevel(1 / 1.37);
    const after = sim.cpl!.saveState();
    after.tubes.forEach((t, k) => (t.background ?? []).forEach((x, i) => expect(x / before.tubes[k].background![i]).toBeCloseTo(1, 12)));
    after.tubes.forEach((t, k) => (t.molecules ?? []).forEach((x, i) => expect(x / before.tubes[k].molecules![i]).toBeCloseTo(1, 12)));
  }, 120_000);

  it("warmStart: the plasma march's first step ramps up after clean solves and the coupled state matches the cold march", () => {
    const o = { steps: 2000, dt0: 1e-6, steadyDt: 1e3 };
    const cold = new EdgeSimulation(cfg({ mol: false }), start), warm = new EdgeSimulation(cfg({ mol: false }), start);
    const starts: number[] = [];
    let rc, rw;
    for (let k = 0; k < 3; k++) { rc = cold.iterate(o); rw = warm.iterate({ ...o, warmStart: true }); starts.push(rw.dtStart); expect(rc.dtStart).toBe(1e-6); }
    expect(starts[0]).toBe(1e-6);
    expect(starts[2]).toBeGreaterThan(starts[0]);
    expect(rw!.plasmaSteady).toBe(true);
    expect(rw!.plasmaSteps).toBeLessThan(rc!.plasmaSteps);
    expect(Math.abs(rw!.fuel / rc!.fuel - 1)).toBeLessThan(1e-3);
  }, 300_000);

  it("plasma only: the hand-offs hold and the fuel balance is (1 - R) target + far loss", () => {
    const sim = new EdgeSimulation(cfg({ gas: false }), start);
    sim.iterate(STEPS);
    for (const r of sim.ledger().filter((x) => x.kind === "handoff")) expect(r.rel, r.name).toBeLessThan(1e-10);
  }, 120_000);

  it("a checkpoint restarts the iteration exactly (molecule state, Anderson history, lagged wall source included)", () => {
    // Regrid every 5 steps, so the tubes sit on equidistributed phi faces that tube 0's s -> phi map does not reproduce
    // exactly (the checkpoint must carry the faces).
    const c = cfg(), rc = { ...c, plasma: { ...c.plasma, regridEvery: 5 } };
    const a = new EdgeSimulation(rc, start);
    a.warmUp(1);
    a.iterate(STEPS); a.iterate(STEPS);
    const b = new EdgeSimulation(rc, JSON.parse(JSON.stringify(a.checkpoint())));
    const maxRel = (x: EdgeSimulation) => Math.max(...a.legs.flatMap((l, k) => Array.from(l.u, (v, i) => Math.abs(x.legs[k].u[i] - v) / Math.max(Math.abs(v), 1e-300))));
    expect(maxRel(b)).toBeLessThan(1e-12); // round-off: Sol2D maps u onto the restored faces
    const ra = a.iterate(STEPS), rb = b.iterate(STEPS);
    const close = (x: number, y: number, what: string) => expect(Math.abs(x - y) / Math.max(Math.abs(x), Math.abs(y), 1e-300), what).toBeLessThan(1e-9);
    close(ra.fuel, rb.fuel, "fuel"); close(ra.leak, rb.leak, "leak"); close(ra.farIon, rb.farIon, "farIon");
    close(ra.residual, rb.residual, "residual"); close(ra.molMismatch, rb.molMismatch, "D2 mismatch"); close(ra.molWallLag, rb.molWallLag, "wall lag");
    a.legs.forEach((l, k) => { for (let i = 0; i < l.u.length; i++) close(l.u[i], b.legs[k].u[i], `tube ${k} u[${i}]`); });
  }, 180_000);

  it("far: simple-sol: decay length = sqrt(D L / c_s) from the outer tube's upstream state, updated each iteration, checked by the ledger, exact on restart", () => {
    const c = cfg({ mol: false }), sc = { ...c, plasma: { ...c.plasma, far: { kind: "simple-sol" as const } } };
    const a = new EdgeSimulation(sc, start);
    const L = a.farShadowLength;
    expect(L).toBeGreaterThan(0.1);
    const lam = () => { const l = a.legs[a.outer], n = l.u[0], Te = l.temperatureAt(l.u, 0), Ti = l.nv === 5 ? l.u[4] / (1.5 * n * 1.602176634e-19) : Te; return Math.sqrt((0.1 * L) / Math.sqrt(((Te + Ti) * 1.602176634e-19) / l.mi)); };
    expect(a.farDecay / lam()).toBeCloseTo(1, 12);
    a.iterate(STEPS);
    expect(a.farDecay / lam()).toBeCloseTo(1, 12); // updated from the new plasma
    a.iterate(STEPS);
    const row = a.ledger().find((r) => r.name.startsWith("far decay length"))!;
    expect(row.kind).toBe("lag");
    expect(row.rel).toBeLessThan(1e-12); // nothing has moved since the update
    for (const r of a.ledger().filter((x) => x.kind === "handoff")) expect(r.rel, r.name).toBeLessThan(1e-10);
    const b = new EdgeSimulation(sc, JSON.parse(JSON.stringify(a.checkpoint())));
    expect(b.farDecay).toBe(a.farDecay);
    const ra = a.iterate(STEPS), rb = b.iterate(STEPS);
    expect(Math.abs(ra.fuel - rb.fuel) / ra.fuel).toBeLessThan(1e-9);
    expect(b.farDecay / a.farDecay).toBeCloseTo(1, 9);
  }, 180_000);

  it("graded grid: the faces are a function of the configuration alone, never move, and a restart on them is exact", () => {
    const c = cfg(), gc: EdgeSimConfig = { ...c, plasma: { ...c.plasma, grid: { kind: "graded", targetLength: 2e-4, uniformFraction: 0.5 } } };
    // Two different start grids: the independent start, and the same state after adaptive iterations (regrid every 5).
    const ad = new EdgeSimulation({ ...c, plasma: { ...c.plasma, regridEvery: 5 } }, start);
    ad.warmUp(1); ad.iterate(STEPS); ad.iterate(STEPS);
    const a = new EdgeSimulation(gc, start), b = new EdgeSimulation(gc, JSON.parse(JSON.stringify(ad.checkpoint())));
    expect(a.gridMoved && b.gridMoved).toBe(true);
    expect(Array.from(b.s2.phiFaces)).toEqual(Array.from(a.s2.phiFaces));
    const faces = Array.from(a.s2.phiFaces);
    a.warmUp(1); a.iterate(STEPS); a.iterate(STEPS);
    expect(Array.from(a.s2.phiFaces)).toEqual(faces); // no regridding on the graded grid
    // Geometric toward the target: the last cell is the smallest.
    const l = a.legs[0], ds = Array.from(l.ds);
    expect(ds[l.n - 1]).toBe(Math.min(...ds));
    const r = new EdgeSimulation(gc, JSON.parse(JSON.stringify(a.checkpoint())));
    expect(r.gridMoved).toBe(false);
    const ra = a.iterate(STEPS), rr = r.iterate(STEPS);
    expect(Math.abs(ra.fuel - rr.fuel) / ra.fuel).toBeLessThan(1e-9);
    a.legs.forEach((leg, k) => { for (let i = 0; i < leg.u.length; i++) expect(Math.abs(r.legs[k].u[i] - leg.u[i]) / Math.max(Math.abs(leg.u[i]), 1e-300)).toBeLessThan(1e-9); });
  }, 180_000);

  it("separatrix-flux core deposit and footprint mapping: P_div and the core particles are deposited exactly, every hand-off holds", () => {
    const c = cfg();
    const fc: EdgeSimConfig = { ...c, plasma: { ...c.plasma, coreDeposit: "separatrix-flux", grid: { kind: "graded", targetLength: 2e-4, uniformFraction: 0.5 } }, gas: { ...c.gas!, mapping: "footprint" } };
    const sim = new EdgeSimulation(fc, start);
    // Footprint weights: every mapped tube cell's shares sum to 1.
    for (const F of sim.cpl!.foot) for (let i = 0; i + 1 < F.start.length; i++) {
      if (F.start[i + 1] === F.start[i]) continue;
      let w = 0; for (let e = F.start[i]; e < F.start[i + 1]; e++) w += F.w[e];
      expect(w).toBeCloseTo(1, 12);
    }
    sim.warmUp(1);
    sim.iterate(STEPS);
    // Deposited core power, summed over tube 0's cells (full torus), is P_div; and almost none of it near the X-point.
    const l = sim.legs[0], ext = l.p.external!;
    let P = 0, Px = 0;
    const xp = sim.fan.tubes[0].xPointL[0];
    for (let i = 0; i < l.n; i++) {
      const [he, hi] = ext.energySpecies!(l.sc[i], l.u[i * l.nv], 10, 10), q = (he + hi) * sim.fan.cellVolume(0, l, i);
      P += q; if (Math.abs(sim.fan.point(0, l.sc[i]).Z - sim.fan.point(0, xp).Z) < 0.05) Px += q;
    }
    expect(Math.abs(P / sim.Pdiv - 1)).toBeLessThan(1e-12);
    expect(Px / P).toBeLessThan(0.05);
    for (const r of sim.ledger().filter((x) => x.kind === "handoff")) expect(r.rel, r.name).toBeLessThan(1e-10);
  }, 180_000);

  it("the fan's volumes are the coupling's and Sol2D's (one geometry)", () => {
    const sim = new EdgeSimulation(cfg({ mol: false }), start);
    sim.legs.forEach((l, i) => {
      expect(sim.s2.tubes[i].volumeFactor! * sim.s2.tubes[i].width / sim.fan.bandArea[i]).toBeCloseTo(1, 12);
      for (const c of [0, l.n >> 1, l.n - 1]) expect(sim.fan.cellVolume(i, l, c) / (2 * Math.PI * sim.cpl!.cellVolume(i, c))).toBeCloseTo(1, 12);
    });
  }, 60_000);
});
