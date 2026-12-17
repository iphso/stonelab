import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { EdgeSimulation, Leg1D, Sol2D, TubeFan, addCoreSources, fanBandEdges, independentStart, type EdgeSimConfig } from "../../src/edge";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
import { dataPath } from "../data";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const H = new HydrogenRates(JSON.parse(readFileSync(fx("../plasma/fixtures/rates_deuterium.json"), "utf8")));
const mk = (n0: number, length = 30) => {
  const l = new Leg1D({ length, nCells: 40, gridPacking: 0.6, qUpstream: 1e3, nUpstream: n0, hydrogen: H, ionMass: 2, recycling: 0, twoTemperature: true, sheathModel: "kinetic", upstreamPin: "fuel-only" });
  (l.p as { nUpstream: number }).nUpstream = 1e8;
  return l;
};

// A private-flux tube (12 m) inside two SOL tubes (30 m): its first 4 m map onto phi in [0, 0.5) (below the X-point,
// closed sideways), the remaining 8 m onto [0.5, 1] beside the separatrix tube's leg. Core sources in the separatrix tube.
function slab() {
  const legs = [mk(0.3e19, 12), mk(1.5e19), mk(1e19)];
  addCoreSources(legs[1], { sCore: 10, particles: 5e24, power: 1e8 });
  const pfr = {
    leg: legs[0], depth: -0.5e-3, width: 1e-3, expansion: () => 1, sharedFrom: 0.5,
    position: (s: number) => (s <= 4 ? s / 8 : 0.5 + (0.5 * (s - 4)) / 8),
    positionInverse: (p: number) => (p <= 0.5 ? 8 * p : 4 + (8 * (p - 0.5)) / 0.5),
  };
  const sl = (k: number) => ({ leg: legs[k], depth: (k - 0.5) * 1e-3, width: 1e-3, expansion: () => 1, position: (s: number) => s / 30, positionInverse: (p: number) => 30 * p });
  return { legs, s2: new Sol2D([pfr, sl(1), sl(2)], { D: 0.2, chiE: 0.5, chiI: 0.5, far: "closed", refTube: 1 }) };
}

describe("Sol2D with a private-flux tube (sharedFrom)", () => {
  it("exchanges only beside the leg: the PFR start and the separatrix tube above it are closed toward each other", () => {
    const { legs, s2 } = slab();
    const m = s2.sharedStart[0];
    expect(m).toBeGreaterThan(0); expect(m).toBeLessThan(legs[0].n);
    expect(s2.sharedStart[1]).toBe(0); expect(s2.sharedStart[2]).toBe(0);
    const u = legs.map((l) => Float64Array.from(l.u)), X = s2.exchange(u);
    for (let i = 0; i < m; i++) { expect(X[0].S[i]).toBe(0); expect(X[0].Qe[i]).toBe(0); expect(X[0].Qi[i]).toBe(0); }
    // Tube 1 above the X-point exchanges with tube 2 only: its exchange there equals the tube-1/2 pair's alone.
    const only12 = new Sol2D([{ leg: legs[1], depth: 0.5e-3, width: 1e-3, expansion: () => 1 }, { leg: legs[2], depth: 1.5e-3, width: 1e-3, expansion: () => 1 }], { D: 0.2, chiE: 0.5, chiI: 0.5, far: "closed", phiFaces: s2.phiFaces });
    const Y = only12.exchange([u[1], u[2]]);
    for (let i = 0; i < m; i++) expect(X[1].S[i]).toBe(Y[0].S[i]);
    expect(X[0].S.slice(m).some((x) => x !== 0)).toBe(true);
  });
  it("converges; every balance closes; the PFR is fed only across the field and carries it to the target", () => {
    const { legs, s2 } = slab();
    expect(s2.solve({ dt0: 1e-7, tol: 1e-8, maxSteps: 4000 }).converged).toBe(true);
    legs.forEach((_, k) => {
      const b = s2.diagnostics(k).balance;
      expect(Math.abs(b.residual) / (Math.abs(b.in) + Math.abs(b.external))).toBeLessThan(1e-4);
    });
    const bud = s2.budget();
    expect(Math.abs(bud.imbalance.particles)).toBeLessThan(1e-12);
    expect(Math.abs(bud.imbalance.energy)).toBeLessThan(1e-12);
    expect(bud.energy[0]).toBeGreaterThan(0); expect(bud.particles[0]).toBeGreaterThan(0);
    // Closed far side, no recycling: the targets take exactly the core source.
    const Nt = legs.reduce((a, l, k) => a + s2.diagnostics(k).targetFlux * l.Af[l.n] / l.Af[0], 0) * 1e-3;
    expect(Nt / (5e24 * 1e-3)).toBeCloseTo(1, 4);
    expect(s2.diagnostics(0).targetFlux).toBeGreaterThan(0);
  });
});

describe("TubeFan with private-flux tubes", () => {
  it("band edges: the separatrix is an edge on both sides", () => {
    expect(fanBandEdges([-3e-3, -1e-3, 1e-3, 3e-3])).toEqual([-4e-3, -2e-3, 0, 2e-3, 4e-3]);
    expect(fanBandEdges([1e-3, 3e-3])).toEqual([0, 2e-3, 4e-3]);
    expect(() => fanBandEdges([-1e-3, 1e-3, 3e-3])).toThrow();
  });
});

// TCV-X21 shot 65402 (single null, baffle-free wall): the PFR case the model is built for. The equilibrium is 3.9 MB of
// open data outside the repo (TCV-X21 dataset, CC BY 4.0; scripts/fetch-data.sh); these checks run where it is present.
const TCV = dataPath("tcvx21");
const haveTcv = existsSync(`${TCV}/65402_t1.eqdsk`);
describe.skipIf(!haveTcv)("TubeFan with private-flux tubes (TCV-X21 65402)", () => {
  const fan = (() => {
    if (!haveTcv) return undefined as unknown as TubeFan;
    const g = parseGeqdsk(readFileSync(`${TCV}/65402_t1.eqdsk`, "utf8"));
    const poly = JSON.parse(readFileSync(`${TCV}/divertor_polygon.json`, "utf8"));
    g.rlim = Float64Array.from(poly.r_points); g.zlim = Float64Array.from(poly.z_points);
    return new TubeFan(Equilibrium.fromGeqdsk(g), [-10e-3, -2e-3, 1e-3, 4e-3, 8e-3], { direction: 1 });
  })();
  it("PFR tubes come first, strike on the SOL tubes' target on the far side of the separatrix, and share the leg", () => {
    expect(fan.sep).toBe(2);
    const sR = fan.tubes.map((t) => t.strike.R), sZ = fan.tubes.map((t) => t.strike.Z);
    for (let i = 0; i < 2; i++) expect(Math.hypot(sR[i] - sR[2], sZ[i] - sZ[2])).toBeLessThan(0.1);
    // Strike points ordered across the separatrix strike (PFR on one side, SOL on the other).
    const along = (i: number) => (sR[i] - sR[2]) * (sR[3] - sR[2]) + (sZ[i] - sZ[2]) * (sZ[3] - sZ[2]);
    expect(along(0)).toBeLessThan(along(1)); expect(along(1)).toBeLessThan(0); expect(along(3)).toBeGreaterThan(0);
    expect(fan.sharedFrom.slice(0, 2)).toEqual([fan.phiX, fan.phiX]);
    expect(fan.sharedFrom.slice(2).every((x) => x === 0)).toBe(true);
    // The target end maps to phi = 1, the start to 0, and the PFR start sits below the X-point.
    for (let i = 0; i < 2; i++) { expect(fan.position(i, 0)).toBe(0); expect(fan.position(i, fan.tubes[i].length)).toBeCloseTo(1, 12); }
  });
  it("PFR volumes and flux: dPsi = (R B_pol)_ref width, volume factor x A ds = 2 pi dPsi ds / B(s)", () => {
    for (const i of [0, 1, 3]) {
      const t = fan.tubes[i].tube, n = t.L.length, k = Math.floor(n / 2);
      const RBp = fan.dPsi(i) / fan.widths[i];
      expect(fan.volumeFactor[i] * fan.tubes[i].area(t.L[k]) / (2 * Math.PI * RBp / t.B[k])).toBeCloseTo(1, 4);
      // poloidalExpansion: the local flux-surface spacing over the reference one.
      expect(t.poloidalExpansion[k] * t.R[k] * t.Bp[k] / RBp).toBeCloseTo(1, 10);
    }
    expect(fan.edges[2]).toBe(0);
  });
});

describe.skipIf(!haveTcv)("EdgeSimulation with private-flux tubes (TCV-X21 65402, plasma only)", () => {
  it("the n_sep control holds the separatrix tube's upstream density, not tube 0's (the deepest PFR tube)", () => {
    const g = parseGeqdsk(readFileSync(`${TCV}/65402_t1.eqdsk`, "utf8"));
    const poly = JSON.parse(readFileSync(`${TCV}/divertor_polygon.json`, "utf8"));
    g.rlim = Float64Array.from(poly.r_points); g.zlim = Float64Array.from(poly.z_points);
    const cfg: EdgeSimConfig = {
      eq: Equilibrium.fromGeqdsk(g), wall: { R: Array.from(g.rlim), Z: Array.from(g.zlim) }, depths: [-4e-3, -1e-3, 1e-3, 3e-3, 6e-3], direction: 1, cells: 24,
      rates: { hydrogen: H, impurity: impurityCooling(JSON.parse(readFileSync(fx("../plasma/fixtures/radas_ar_ne.json"), "utf8")).argon) },
      plasma: { D: 0.2, chiE: 1, chiI: 1, far: 3e-3, Psep: 0.16e6, fDiv: 0.35, nsep: 0.06e20, cz: 0, ionMass: 2, recycling: 0.99, sheathFlux: "consistent", grid: { kind: "adaptive" }, coreDeposit: "volume" },
      coupling: { relax: 0.5, anderson: 0 },
    };
    const sim = new EdgeSimulation(cfg, independentStart(cfg, 5e-3, { maxSteps: 3000 }));
    expect(sim.fan.sep).toBe(2);
    let r = sim.iterate({ steps: 3000 });
    for (let k = 0; k < 3 && !r.plasmaSteady; k++) r = sim.iterate({ steps: 3000 });
    const nu = sim.legs.map((l) => l.u[0]);
    expect(nu[2] / cfg.plasma.nsep).toBeCloseTo(1, 3);
    expect(Math.abs(nu[0] / cfg.plasma.nsep - 1)).toBeGreaterThan(0.05);
    for (const x of sim.ledger().filter((x) => x.kind === "handoff")) expect(x.rel, x.name).toBeLessThan(1e-10);
  }, 300_000);
});
