// Transient energy (solveEnergy `transient`, cellCapacity): exact conduction solution, conservation,
// and the steady limit of a heated channel.
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces } from "../../src/coldplate/grid";
import { FlowSolver } from "../../src/coldplate/flow";
import { assembleEnergy, cellCapacity, solveEnergy } from "../../src/coldplate/energy";
import type { ConductionProblem } from "../../src/coldplate/conduction";

const erfc = (x: number) => {
  // Abramowitz & Stegun 7.1.26 is too coarse here; use the continued-fraction-free series / asymptotic split.
  const t = 1 / (1 + 0.5 * Math.abs(x));
  const y = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? y : 2 - y; // Numerical Recipes erfcc, |error| < 1.2e-7
};

describe("energy: transient steps", () => {
  it("semi-infinite solid under a surface flux: T(x, t) exact to <1% (Euler first order, BDF2 second order), energy to round-off", () => {
    const L = 0.1, n = 200, k = 400, rhoCp = 3.45e6, q = 1e5, t = 4;
    const alpha = k / rhoCp;
    const grid = new Grid3(axisFaces([{ length: L, n }]), axisFaces([{ length: 0.01, n: 1 }]), axisFaces([{ length: 0.01, n: 1 }]));
    const flow = new FlowSolver({ grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1000, mu: 1e-3, boundaries: [] }); // stagnant
    const conduction: ConductionProblem = { grid, mat: new Uint8Array(grid.n), materials: [{ name: "copper", k, rhoCp }], boundaries: [{ name: "heater", side: "x-", kind: "flux", q }] };
    const op = assembleEnergy({ conduction, flow, cp: 4180, Tin: 300 });
    const cap = cellCapacity(conduction);
    const exact = (x: number) => ((2 * q) / k) * (Math.sqrt((alpha * t) / Math.PI) * Math.exp((-x * x) / (4 * alpha * t)) - (x / 2) * erfc(x / (2 * Math.sqrt(alpha * t))));
    const run = (dt: number, bdf2: boolean) => {
      let T: Float64Array = new Float64Array(grid.n).fill(300), Told: Float64Array | undefined;
      for (let s = 0; s < Math.round(t / dt); s++) {
        const r = solveEnergy(op, { scheme: "upwind", transient: { cap, dt, old: T, old2: bdf2 && s > 0 ? Told : undefined } });
        Told = T; T = r.T;
      }
      let emax = 0, stored = 0;
      for (let i = 0; i < n; i++) { emax = Math.max(emax, Math.abs(T[i]! - 300 - exact(grid.xc[i]!))); stored += cap[i]! * (T[i]! - 300); }
      return { err: emax / exact(0), stored };
    };
    const e1 = run(0.2, false), e2 = run(0.1, false), b1 = run(0.2, true), b2 = run(0.1, true);
    console.log(`slab: max |T - exact| / T_s Euler ${(e1.err * 100).toFixed(3)}% / ${(e2.err * 100).toFixed(3)}%, BDF2 ${(b1.err * 100).toFixed(4)}% / ${(b2.err * 100).toFixed(4)}% (dt 0.2 / 0.1)`);
    expect(e1.err / e2.err).toBeGreaterThan(1.6);
    expect(b2.err).toBeLessThan(0.01);
    expect(b1.err).toBeLessThan(e1.err / 3);
    // Conservation: the heat stored equals q A t (adiabatic elsewhere), Euler and BDF2.
    expect(e2.stored / (q * 1e-4 * t)).toBeCloseTo(1, 9);
    expect(b2.stored / (q * 1e-4 * t)).toBeCloseTo(1, 9);
  });

  it("heated channel marched to steady state equals the steady solve; a power pulse decays back", () => {
    const H = 1e-3, Lx = 10e-3, mu = 1e-3, rho = 1000, cp = 4180, U = 0.1;
    const grid = new Grid3(axisFaces([{ length: Lx, n: 20 }]), axisFaces([{ length: 0.5e-3, n: 3 }, { length: H, n: 10 }]), axisFaces([{ length: 1e-3, n: 1 }]));
    const mat = new Uint8Array(grid.n);
    for (let k = 0; k < grid.nz; k++) for (let j = 0; j < 3; j++) for (let i = 0; i < grid.nx; i++) mat[grid.idx(i, j, k)] = 1;
    const flow = new FlowSolver({
      grid, fluid: Uint8Array.from(mat, (m) => (m === 0 ? 1 : 0)), rho, mu,
      boundaries: [{ name: "in", side: "x-", kind: "inlet", velocity: U }, { name: "out", side: "x+", kind: "outlet", p: 0 },
        { name: "top", side: "y+", kind: "symmetry" }, { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
    });
    flow.solve({ tol: 1e-10, maxOuter: 3000 });
    const conduction: ConductionProblem = {
      grid, mat, materials: [{ name: "water", k: 0.6, rhoCp: rho * cp }, { name: "copper", k: 390, rhoCp: 3.45e6 }],
      boundaries: [{ name: "heater", side: "y-", kind: "flux", q: 2e5 }],
    };
    const op = assembleEnergy({ conduction, flow, cp, Tin: 300 });
    const steady = solveEnergy(op, { scheme: "vanleer" }).T;
    const cap = cellCapacity(conduction);
    let T: Float64Array = new Float64Array(grid.n).fill(300), Told: Float64Array | undefined;
    for (let s = 0; s < 200; s++) { const r = solveEnergy(op, { scheme: "vanleer", transient: { cap, dt: 0.05, old: T, old2: s > 0 ? Told : undefined } }); Told = T; T = r.T; }
    let d = 0, rise = 0;
    for (let c = 0; c < grid.n; c++) { d = Math.max(d, Math.abs(T[c]! - steady[c]!)); rise = Math.max(rise, steady[c]! - 300); }
    // Heater off: the plate relaxes towards Tin.
    let T2 = T;
    for (let s = 0; s < 40; s++) T2 = solveEnergy(op, { scheme: "vanleer", transient: { cap, dt: 0.05, old: T2, heatScale: 0 } }).T;
    let rise2 = 0;
    for (let c = 0; c < grid.n; c++) rise2 = Math.max(rise2, T2[c]! - 300);
    console.log(`channel: steady rise ${rise.toFixed(3)} K, marched (10 s) differs by ${d.toExponential(2)} K; 2 s after the heater stops ${rise2.toFixed(3)} K`);
    expect(d).toBeLessThan(1e-3 * rise);
    expect(rise2).toBeLessThan(0.5 * rise);
  });
});
