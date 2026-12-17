// The axisymmetric RANS core (src/flow/rans.ts): exact continuity, a laminar analytic case
// with its convergence order, a turbulent limiting case, and an obstacle's free stream-function
// constant.
import { describe, expect, it } from "vitest";
import { AxiMesh, maxDivergence, solveRans, type AxiGrid, type Opening } from "../../src/flow/rans";

function pipe(nr: number, nzPerR: number, R: number) {
  const h = R / nr, nz = nzPerR * nr;
  const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
  return { g, h, nz };
}

describe("rans: laminar pipe (Hagen-Poiseuille)", () => {
  // uniform inflow and outflow; at Re = 2 the middle of a 4-diameter pipe is fully developed
  const run = (nr: number) => {
    const R = 0.1, U = 0.01, nu = 1e-3, { g, h, nz } = pipe(nr, 8, R);
    const ops: Opening[] = [];
    for (let i = 0; i < nr; i++) ops.push({ dir: "z", i, j: 0, v: U }, { dir: "z", i, j: nz, v: U });
    const r = solveRans(g, ops, { closure: "laminar", nu, maxIter: 60, tol: 1e-10 });
    const jm = nz / 2;
    let err = 0;
    for (let i = 0; i < nr; i++) {
      const a = i * h, b = (i + 1) * h; // cell average of 2U(1 - r^2/R^2), area-weighted
      const exact = 2 * U * ((b * b - a * a) / 2 - (b ** 4 - a ** 4) / (4 * R * R)) / ((b * b - a * a) / 2);
      err = Math.max(err, Math.abs(r.w[jm * nr + i]! - exact) / (2 * U));
    }
    const tau = Math.abs(r.tauR[jm * (nr + 1) + nr]!); // wall shear / rho, exact 4 nu U / R
    return { r, err, tauErr: Math.abs(tau - 4 * nu * U / R) / (4 * nu * U / R) };
  };
  it("matches the parabola, second order, with exact continuity", () => {
    const a = run(10), b = run(20);
    expect(a.r.converged).toBe(true);
    expect(a.err).toBeLessThan(0.006);
    expect(b.err).toBeLessThan(a.err / 3);          // ~4x per halving
    expect(a.tauErr).toBeLessThan(0.012);
    expect(b.tauErr).toBeLessThan(a.tauErr / 3);
    expect(a.r.divergence).toBeLessThan(1e-12);
    expect(b.r.divergence).toBeLessThan(1e-11);
  });
});

describe("rans: turbulent pipe, k-epsilon + wall functions", () => {
  it("developed friction factor within 10% of Colebrook at Re 1e5", () => {
    const R = 0.05, nr = 10, U = 1, nu = 1e-6, { g, nz } = pipe(nr, 40, R);
    const ops: Opening[] = [];
    for (let i = 0; i < nr; i++) ops.push({ dir: "z", i, j: 0, v: U, length: 0.014, intensity: 0.05 }, { dir: "z", i, j: nz, v: U });
    const r = solveRans(g, ops, { closure: "k-epsilon", nu, tol: 1e-5 });
    expect(r.converged).toBe(true);
    const Re = 2 * R * U / nu;
    let fC = 0.02;
    for (let k = 0; k < 50; k++) fC = (-2 * Math.log10(2.51 / (Re * Math.sqrt(fC)))) ** -2;
    const f = 8 * Math.abs(r.tauR[Math.round(0.85 * nz) * (nr + 1) + nr]!) / (U * U);
    expect(Math.abs(f / fC - 1)).toBeLessThan(0.1);
    // nu_t >> nu in the core, and the wall cell is in the log layer
    expect(r.nut[Math.round(0.85 * nz) * nr]!).toBeGreaterThan(50 * nu);
    expect(r.divergence).toBeLessThan(1e-11);
  });
});

describe("rans: a box with an obstacle (a hole in the domain)", () => {
  // 2 m x 3 m annular box at R 1..3 m, a 0.6 m block in the middle, inflow on the floor's
  // inner half, outflow on the roof's outer half: the flow must pass on both sides
  const h = 0.1, nr = 20, nz = 30;
  const fluid = new Uint8Array(nr * nz).fill(1);
  for (let j = 12; j < 18; j++) for (let i = 7; i < 13; i++) fluid[j * nr + i] = 0;
  const g: AxiGrid = { r0: 1, z0: 0, h, nr, nz, fluid };
  const ops: Opening[] = [];
  for (let i = 0; i < 10; i++) ops.push({ dir: "z", i, j: 0, v: 0.05 });
  let qin = 0;
  for (let i = 0; i < 10; i++) qin += 0.05 * 2 * Math.PI * (1 + (i + 0.5) * h) * h;
  let aout = 0;
  for (let i = 10; i < nr; i++) aout += 2 * Math.PI * (1 + (i + 0.5) * h) * h;
  for (let i = 10; i < nr; i++) ops.push({ dir: "z", i, j: nz, v: qin / aout });
  it("conserves mass in every cell and splits the flow around the block", () => {
    for (const closure of ["laminar", "k-epsilon"] as const) {
      const r = solveRans(g, ops, { closure, nu: closure === "laminar" ? 0.01 : 1e-6, maxIter: 300 });
      expect(r.converged).toBe(true);
      const m = new AxiMesh(g, ops);
      expect(maxDivergence(m, r.u, r.w)).toBeLessThan(1e-12);
      // flux through the row at mid-block, left and right of it
      const j = 15;
      let left = 0, right = 0;
      for (let i = 0; i < nr; i++) {
        if (!fluid[j * nr + i]) continue;
        const q = 0.5 * (r.w[j * nr + i]! + r.w[(j + 1) * nr + i]!) * 2 * Math.PI * (1 + (i + 0.5) * h) * h;
        if (i < 7) left += q; else right += q;
      }
      expect((left + right) / qin).toBeCloseTo(1, 6);
      expect(left).toBeGreaterThan(0.05 * qin);
      expect(right).toBeGreaterThan(0.05 * qin);
    }
  });
  it("rejects unbalanced openings and openings that are not on the boundary", () => {
    expect(() => solveRans(g, [{ dir: "z", i: 0, j: 0, v: 1 }], { closure: "laminar" })).toThrow(/balance/);
    expect(() => solveRans(g, [{ dir: "z", i: 0, j: 5, v: 1 }], { closure: "laminar" })).toThrow(/wall face/);
  });
});

describe("rans: high-Re similarity", () => {
  it("doubling the flow doubles the velocity field (to the wall functions' Re dependence)", () => {
    const h = 0.1, nr = 16, nz = 24;
    const g: AxiGrid = { r0: 0.5, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const mk = (v: number): Opening[] => [{ dir: "z", i: 2, j: 0, v, length: 0.01 }, { dir: "z", i: 3, j: 0, v, length: 0.01 },
      ...Array.from({ length: 4 }, (_, q) => ({ dir: "z" as const, i: 12 + q, j: nz, v: 1 }))];
    const bal = (v: number) => {
      const ops = mk(v);
      const qin = [2, 3].reduce((s, i) => s + v * 2 * Math.PI * (0.5 + (i + 0.5) * h) * h, 0);
      const aout = [12, 13, 14, 15].reduce((s, i) => s + 2 * Math.PI * (0.5 + (i + 0.5) * h) * h, 0);
      return ops.map((o) => (o.j === nz ? { ...o, v: qin / aout } : o));
    };
    const a = solveRans(g, bal(0.5), { nu: 1e-6 }), b = solveRans(g, bal(1), { nu: 1e-6 });
    expect(a.converged && b.converged).toBe(true);
    let num = 0, den = 0;
    for (let f = 0; f < a.w.length; f++) { num += (b.w[f]! - 2 * a.w[f]!) ** 2; den += (b.w[f]!) ** 2; }
    expect(Math.sqrt(num / den)).toBeLessThan(0.05);
  });
});

describe("rans: body force (closed cylinder, no openings)", () => {
  // axial force F in the core r < a of a long closed cylinder; far from the ends the flow is
  // fully developed: nu (1/r)(r w')' = G - f(r), w(R) = 0, zero net flux fixes G
  const R = 0.1, a = 0.05, F = 1e-4, nu = 1e-3;
  const exactW = (r: number) => {
    const wOf = (G: number, x: number) => x >= a
      ? -(G * (R * R - x * x) / 4 - F * a * a / 2 * Math.log(R / x)) / nu
      : -(G * (R * R - a * a) / 4 - F * a * a / 2 * Math.log(R / a)) / nu - (G - F) * (a * a - x * x) / (4 * nu);
    const flux = (G: number) => { let s = 0; const n = 2000; for (let k = 0; k < n; k++) { const x = (k + 0.5) * R / n; s += wOf(G, x) * x; } return s; };
    const G = -flux(0) / (flux(1) - flux(0));   // flux is linear in G
    return wOf(G, r);
  };
  it("a gradient force drives nothing; a core force gives the developed recirculation", () => {
    const nr = 20, h = R / nr, nz = 16 * nr;
    const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const still = solveRans(g, [], { closure: "laminar", nu, maxIter: 30, tol: 1e-10, vRef: 1e-3, force: () => [0, -9.81] });
    expect(Math.max(...Array.from(still.w).map(Math.abs))).toBeLessThan(1e-12);
    const r = solveRans(g, [], { closure: "laminar", nu, maxIter: 60, tol: 1e-10, vRef: 1e-3, force: (x) => [0, x < a ? F : 0] });
    const jm = nz / 2, wMax = exactW(1e-9);
    let err = 0;
    for (let i = 0; i < nr; i++) err = Math.max(err, Math.abs(r.w[jm * nr + i]! - exactW((i + 0.5) * h)) / wMax);
    expect(err).toBeLessThan(0.02);
    expect(r.divergence).toBeLessThan(1e-9);
  });
});

describe("drift-flux gas", () => {
  it("in still liquid a gas column rises at the slip velocity: alpha = Q / (u_s A); all gas leaves", async () => {
    const { gasFraction } = await import("../../src/flow/drift");
    const nr = 10, nz = 30, h = 0.01, Q = 1e-5, slip = 0.2;
    const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const still = { grid: g, u: new Float64Array((nr + 1) * nz), w: new Float64Array(nr * (nz + 1)), nut: new Float64Array(nr * nz) };
    const src = new Float64Array(nr * nz); src[3] = Q;  // cell (3, 0)
    const r = gasFraction(still, src, { slip, D0: 0 });
    const A = 2 * Math.PI * 3.5 * h * h;
    expect(r.alpha[20 * nr + 3]! / (Q / (slip * A))).toBeCloseTo(1, 10);
    expect(r.alpha[20 * nr + 4]!).toBe(0);
    expect(r.outflow / Q).toBeCloseTo(1, 10);
  });
  it("a bottom-centre plume drives a recirculation and conserves gas", async () => {
    const { solveBubbly } = await import("../../src/flow/drift");
    const nr = 12, nz = 24, h = 0.25 / nr;
    const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const src = new Float64Array(nr * nz); src[0] = 2e-4;
    const r = solveBubbly(g, src, { drift: { slip: 0.3 }, vRef: 0.3 });
    expect(r.outflow / 2e-4).toBeCloseTo(1, 6);
    expect(r.flow.w[(nz / 2) * nr]!).toBeGreaterThan(0.1);                    // up the axis
    expect(r.flow.w[(nz / 2) * nr + nr - 1]!).toBeLessThan(0);                // down the wall
    expect(r.flow.divergence).toBeLessThan(1e-8);
  });
  it("bubble-induced turbulence raises k in the plume and slows it (more mixing)", async () => {
    const { solveBubbly } = await import("../../src/flow/drift");
    const nr = 12, nz = 24, h = 0.25 / nr;
    const g: AxiGrid = { r0: 0, z0: 0, h, nr, nz, fluid: new Uint8Array(nr * nz).fill(1) };
    const src = new Float64Array(nr * nz); src[0] = 2e-4;
    const off = solveBubbly(g, src, { drift: { slip: 0.3 }, vRef: 0.3 });
    const on = solveBubbly(g, src, { drift: { slip: 0.3 }, vRef: 0.3, bit: 1 });
    const c = (nz / 2) * nr;
    expect(on.flow.k[c]!).toBeGreaterThan(off.flow.k[c]!);
    expect(on.flow.w[c]!).toBeLessThan(off.flow.w[c]!);
    expect(on.outflow / 2e-4).toBeCloseTo(1, 6);
  });
});
