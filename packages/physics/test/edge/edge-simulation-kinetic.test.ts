// EdgeSimulation with kinetic (Monte Carlo) atoms: the tubes pinned to the Monte Carlo field instead of exchanging with
// the diffusive one. The same small example-tokamak case as edge-simulation.test.ts (3 tubes, 16 cells, D2 molecules, floor
// pump, far-SOL screening, core leak), on the CPU Monte Carlo. Nothing here is converged; these tests check what must
// hold anyway: every hand-off, the nuclei identity with the pinned-mode atom lag, exact restarts, determinism.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import { HydrogenRates, MolecularRates, impurityCooling } from "../../src/atomic";
import { EdgeSimulation, balanceProblems, independentStart, type EdgeSimConfig, type EdgeSimState } from "../../src/edge";
import { Equilibrium } from "../../src/magnetics";
import { solveKinetic } from "../../src/neutrals/kinetic";
import { exampleGeqdsk } from "./example-machine";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const json = (p: string) => JSON.parse(readFileSync(fx(p), "utf8"));
const g = exampleGeqdsk();
const cfg = (o: { mol?: boolean; nsepControl?: "gas" | "fuel"; kinetic?: boolean } = {}): EdgeSimConfig => ({
  eq: Equilibrium.fromGeqdsk(g), wall: { R: Array.from(g.rlim), Z: Array.from(g.zlim) }, depths: [0.5e-3, 1.5e-3, 3e-3], direction: -1, cells: 16,
  rates: { hydrogen: new HydrogenRates(json("../plasma/fixtures/rates_deuterium.json")), impurity: impurityCooling(json("../plasma/fixtures/radas_ar_ne.json").argon), molecular: new MolecularRates(json("../plasma/fixtures/amjuel_h2.json")) },
  plasma: { D: 0.1, chiE: 0.2, chiI: 0.2, far: 2e-3, Psep: 40e6, fDiv: 0.4, nsep: 0.5e20, cz: 0, ionMass: 2, recycling: 1, sheathFlux: "consistent", grid: { kind: "graded", targetLength: 2e-4, uniformFraction: 0.5 }, coreDeposit: "separatrix-flux" },
  gas: {
    res: 0.1, zTop: 0, mapping: "footprint", floorPump: { z: -2.3, speed: 30 }, ...(o.mol === false ? {} : { molecules: { fraction: 1, wallRecombination: 1 } }),
    ...(o.kinetic === false ? {} : { kinetic: { histories: 600, seed: 3 } }),
  },
  coupling: { relax: 0.5, nsepControl: o.nsepControl ?? "gas" },
});
const STEPS = { steps: 15 };

describe("EdgeSimulation with kinetic atoms (pinned tubes, CPU Monte Carlo)", () => {
  let start: EdgeSimState;
  beforeAll(() => { start = independentStart(cfg(), 1e-3, { maxSteps: 3000 }); }, 120_000);

  it("refuses Sol2D's tube-to-tube neutrals (the Monte Carlo moves the atoms between tubes)", () => {
    const c = cfg();
    expect(() => new EdgeSimulation({ ...c, plasma: { ...c.plasma, neutralsBetweenTubes: true } }, start)).toThrow(/neutralsBetweenTubes/);
    const sim = new EdgeSimulation(c, start);
    expect(sim.kinetic).toBe(true);
    expect(sim.s2.o.neutrals).toBe(false);
    for (const l of sim.legs) { expect(l.p.neutralPin).toBeDefined(); expect(l.p.neutralEscape).toBeUndefined(); }
  });

  it("every hand-off holds to round-off, and the nuclei identity closes with the pinned atom lag (both n_sep controls)", () => {
    for (const nsepControl of ["gas", "fuel"] as const) {
      const sim = new EdgeSimulation(cfg({ nsepControl }), start);
      sim.warmUp(1);
      const r = sim.iterate(STEPS);
      const rows = sim.ledger();
      const hand = rows.filter((x) => x.kind === "handoff");
      expect(hand.length).toBeGreaterThanOrEqual(10);
      for (const x of hand) expect(x.rel, `${nsepControl}: ${x.name}`).toBeLessThan(1e-10);
      expect(rows.some((x) => x.name.startsWith("tube neutral books"))).toBe(false); // pinned: not a balance
      const lag = rows.find((x) => x.name.startsWith("atoms ionised"))!;
      expect(lag.kind).toBe("lag");
      expect(lag.a).toBeGreaterThan(0);
      const id = rows.find((x) => x.name.startsWith("nuclei identity"))!;
      expect(id.rel, `${nsepControl}: ${id.a} vs ${id.b}`).toBeLessThan(1e-6);
      expect(sim.converged({}, rows).ok).toBe(false);
      // Reported (not gated): the tubes' fluid rebuild of the atom -> ion energy and momentum exchange vs the tallies.
      for (const name of ["atom energy to the ions", "atom parallel momentum to the ions"]) {
        const x = rows.find((y) => y.name.startsWith(name))!;
        expect(x.kind).toBe("resolution");
        expect(Number.isFinite(x.a) && Number.isFinite(x.b) && x.b !== 0).toBe(true);
        if (nsepControl === "gas") console.log(`${name}: tubes ${x.a.toExponential(3)} MC ${x.b.toExponential(3)} rel ${x.rel.toExponential(2)}`);
      }
      // A pinned leg's own neutral books are not a balance: balanceProblems leaves them alone.
      sim.legs.forEach((_, k) => expect(balanceProblems(sim.diag(k)).some((m) => m.startsWith("neutrals deliver"))).toBe(false));
      // The tubes see the Monte Carlo atoms' own temperature (CX-heated above the 3 eV birth energy somewhere).
      expect(Math.max(...sim.legs.flatMap((l) => Array.from(l.p.neutralPin!.temp!)))).toBeGreaterThan(3);
      if (nsepControl === "gas") expect(r.level).toBeGreaterThan(0);
    }
  }, 300_000);

  it("the asynchronous path (iterateAsync / ledgerAsync with the CPU Monte Carlo behind a promise) is the synchronous one", async () => {
    const solver = async (gr: Parameters<typeof solveKinetic>[0], inp: Parameters<typeof solveKinetic>[1]) => solveKinetic(gr, inp);
    const a = new EdgeSimulation(cfg(), start), b = new EdgeSimulation(cfg(), start);
    a.warmUp(1); await b.warmUpAsync(1, solver);
    const ra = a.iterate(STEPS), rb = await b.iterateAsync(STEPS, solver);
    expect(rb.fuel).toBe(ra.fuel); expect(rb.residual).toBe(ra.residual);
    a.legs.forEach((l, k) => expect(Array.from(b.legs[k].u)).toEqual(Array.from(l.u)));
    const la = a.ledger(), lb = await b.ledgerAsync({}, solver);
    expect(lb.map((x) => [x.name, x.a, x.b])).toEqual(la.map((x) => [x.name, x.a, x.b]));
  }, 300_000);

  it("nsepControl gas: scaling the neutral level and back is an exact round trip on the pins", () => {
    const sim = new EdgeSimulation(cfg(), start);
    sim.warmUp(1);
    sim.iterate(STEPS);
    const before = sim.cpl!.saveState();
    sim.cpl!.scaleNeutralLevel(1.37);
    const mid = sim.cpl!.saveState();
    mid.tubes.forEach((t, k) => t.pin!.forEach((x, i) => expect(x / before.tubes[k].pin![i]).toBeCloseTo(1.37, 12)));
    sim.cpl!.scaleNeutralLevel(1 / 1.37);
    const after = sim.cpl!.saveState();
    after.tubes.forEach((t, k) => t.pin!.forEach((x, i) => expect(x / before.tubes[k].pin![i]).toBeCloseTo(1, 12)));
  }, 120_000);

  it("a checkpoint restarts exactly (pinned density, atom temperature and parallel velocity included)", () => {
    const a = new EdgeSimulation(cfg(), start);
    a.warmUp(1);
    a.iterate(STEPS); a.iterate(STEPS);
    const ck = JSON.parse(JSON.stringify(a.checkpoint()));
    expect(ck.coupling.tubes[0].pinTemp.length).toBe(a.legs[0].n);
    const b = new EdgeSimulation(cfg(), ck);
    const ra = a.iterate(STEPS), rb = b.iterate(STEPS);
    const close = (x: number, y: number, what: string) => expect(Math.abs(x - y) / Math.max(Math.abs(x), Math.abs(y), 1e-300), what).toBeLessThan(1e-9);
    close(ra.fuel, rb.fuel, "fuel"); close(ra.residual, rb.residual, "residual");
    a.legs.forEach((l, k) => { for (let i = 0; i < l.u.length; i++) close(l.u[i], b.legs[k].u[i], `tube ${k} u[${i}]`); });
  }, 300_000);

  it("the default (no kinetic) is the exchange coupling, untouched", () => {
    const sim = new EdgeSimulation(cfg({ kinetic: false }), start);
    expect(sim.kinetic).toBe(false);
    expect(sim.s2.o.neutrals).toBe(true);
    for (const l of sim.legs) expect(l.p.neutralEscape).toBeDefined();
  });
});
