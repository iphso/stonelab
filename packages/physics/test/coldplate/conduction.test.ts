/**
 * Validation rungs 0-2 for cold-plate conduction (f64 CPU reference):
 *   rung 2  composite wall with contact resistances, flux in, convection out: exact to round-off
 *           on random graded grids (the series face conductance is exact for 1-D flux);
 *   rung 0  single-material manufactured solution on stretched grids with all three boundary
 *           kinds: second-order convergence;
 *   rung 1  conjugate manufactured solution across a face-aligned interface at conductivity
 *           ratios 667 and 1000, with and without contact resistance, with a nonzero source at
 *           the interface (where Domino et al. saw their scheme drop to first order): second order
 *           in temperature and in interface heat flux.
 * Every case also closes its f64 energy audit.
 */
import { describe, expect, it } from "vitest";
import { assembleConduction, auditEnergy, relativeRhs, type BoundaryPatch, type ConductionProblem } from "../../src/coldplate/conduction";
import { Grid3, axisFaces, paintBox, uniformFaces } from "../../src/coldplate/grid";
import { pcg } from "../../src/stencil/krylov";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

/** Solves for theta = T - Tref (relative storage), returns absolute T. */
function solve(p: ConductionProblem, Tref = 0) {
  const op = assembleConduction(p);
  const theta = new Float64Array(p.grid.n);
  const res = pcg(op, relativeRhs(op, Tref), theta, { tol: 1e-12, maxIter: 20_000 });
  const T = theta.map((v) => v + Tref);
  return { op, T, res, audit: auditEnergy(op, theta, Tref) };
}

describe("rung 2: composite wall", () => {
  it("copper / contact / water-like / contact / aluminium: exact to round-off on random grids", () => {
    // Layers along z (m, W/mK): copper 2 mm, k=0.6 film 0.3 mm (ratio 650 to copper), aluminium 3 mm.
    const layers = [
      { d: 2e-3, k: 390 },
      { d: 0.3e-3, k: 0.6 },
      { d: 3e-3, k: 167 },
    ];
    const R12 = 2e-5, R23 = 5e-6, Rbase = 1e-5; // m^2 K/W
    const q = 2e5, h = 3e4, Tinf = 300; // flux in at z-, convection out at z+
    const rand = rng(7);
    // Random face positions inside each layer (sorted), so cells are strongly non-uniform.
    const zf: number[] = [0];
    let z0 = 0;
    for (const L of layers) {
      const n = 5 + Math.floor(rand() * 6);
      const cuts = Array.from({ length: n - 1 }, () => z0 + L.d * (0.02 + 0.96 * rand())).sort((a, b) => a - b);
      zf.push(...cuts, z0 + L.d);
      z0 += L.d;
    }
    const grid = new Grid3(axisFaces([{ length: 0.01, n: 3, beta: 1 }]), uniformFaces(0, 0.02, 2), Float64Array.from(zf));
    const mat = new Uint8Array(grid.n);
    let zb = 0;
    layers.forEach((L, id) => {
      paintBox(grid, mat, [0, 0.01, 0, 0.02, zb, zb + L.d], id);
      zb += L.d;
    });
    const boundaries: BoundaryPatch[] = [
      { name: "heater", side: "z-", kind: "flux", q },
      { name: "coolant", side: "z+", kind: "convection", h, Tinf, R: Rbase },
    ];
    const p: ConductionProblem = {
      grid, mat, materials: layers.map((L, i) => ({ name: `L${i}`, k: L.k })),
      contacts: [{ a: 0, b: 1, R: R12 }, { a: 1, b: 2, R: R23 }], boundaries,
    };
    const { T, res, audit } = solve(p, Tinf);
    expect(res.converged).toBe(true);

    // Exact: piecewise linear, walking down from the coolant.
    const exact = (z: number) => {
      let T = Tinf + q / h + q * Rbase; // wall-side of the aluminium top face
      let top = z0;
      for (let l = layers.length - 1; l >= 0; l--) {
        const L = layers[l]!;
        const bottom = top - L.d;
        if (z >= bottom) return T + (q * (top - z)) / L.k;
        T += (q * L.d) / L.k + (l === 2 ? q * R23 : l === 1 ? q * R12 : 0);
        top = bottom;
      }
      throw new Error("z outside wall");
    };
    let err = 0;
    for (let c = 0; c < grid.n; c++) err = Math.max(err, Math.abs(T[c]! - exact(grid.zc[Math.floor(c / (grid.nx * grid.ny))]!)));
    const rise = exact(0) - Tinf;
    console.log(`composite wall: ${grid.nz} z cells, max |T - exact| = ${err.toExponential(2)} K of ${rise.toFixed(3)} K rise; ` +
      `closure ${audit.closure.toExponential(1)}; ${res.iterations} PCG iterations`);
    expect(err / rise).toBeLessThan(1e-11);
    const area = 0.01 * 0.02;
    expect(audit.patchHeat[0]! / (q * area) - 1).toBeLessThan(1e-14);
    expect(Math.abs(audit.patchHeat[1]! / (q * area) + 1)).toBeLessThan(1e-10);
    expect(Math.abs(audit.closure)).toBeLessThan(1e-10);
  });
});

/** Observed orders between successive grids. */
const orders = (e: number[]) => e.slice(1).map((v, i) => Math.log2(e[i]! / v));

describe("rung 0: single-material manufactured solution", () => {
  it("second order on stretched grids with temperature, flux and convection boundaries", () => {
    const k = 2.5, h = 4;
    const a = 1.3, bb = 1.1, c = 0.7;
    const T = (x: number, y: number, z: number) => 2 + Math.cos(a * x + 0.2) * Math.sin(bb * y + 0.4) * Math.cosh(c * z);
    const Tx = (x: number, y: number, z: number) => -a * Math.sin(a * x + 0.2) * Math.sin(bb * y + 0.4) * Math.cosh(c * z);
    const Ty = (x: number, y: number, z: number) => bb * Math.cos(a * x + 0.2) * Math.cos(bb * y + 0.4) * Math.cosh(c * z);
    const Tz = (x: number, y: number, z: number) => c * Math.cos(a * x + 0.2) * Math.sin(bb * y + 0.4) * Math.sinh(c * z);
    const lap = (x: number, y: number, z: number) => -(a * a + bb * bb - c * c) * (T(x, y, z) - 2);
    const errs: number[] = [], errsInf: number[] = [];
    for (const m of [8, 16, 32]) {
      const grid = new Grid3(
        axisFaces([{ length: 1, n: m, cluster: "both", beta: 1.5 }]),
        axisFaces([{ length: 0.8, n: m, cluster: "start", beta: 1.2 }]),
        axisFaces([{ length: 0.4, n: m / 2 }, { length: 0.6, n: m, cluster: "end", beta: 1 }]),
      );
      const S = new Float64Array(grid.n);
      for (let kk = 0; kk < grid.nz; kk++)
        for (let j = 0; j < grid.ny; j++)
          for (let i = 0; i < grid.nx; i++) S[grid.idx(i, j, kk)] = -k * lap(grid.xc[i]!, grid.yc[j]!, grid.zc[kk]!);
      const boundaries: BoundaryPatch[] = [
        { name: "x-", side: "x-", kind: "temperature", T },
        { name: "x+", side: "x+", kind: "convection", h, Tinf: (x, y, z) => T(x, y, z) + (k / h) * Tx(x, y, z) },
        { name: "y-", side: "y-", kind: "flux", q: (x, y, z) => -k * Ty(x, y, z) },
        { name: "y+", side: "y+", kind: "temperature", T },
        { name: "z-", side: "z-", kind: "convection", h, Tinf: (x, y, z) => T(x, y, z) - (k / h) * Tz(x, y, z) },
        { name: "z+", side: "z+", kind: "flux", q: (x, y, z) => k * Tz(x, y, z) },
      ];
      const { T: sol, res, audit } = solve({ grid, mat: new Uint8Array(grid.n), materials: [{ name: "m", k }], boundaries, sourceDensity: S });
      expect(res.converged).toBe(true);
      expect(Math.abs(audit.closure)).toBeLessThan(1e-10);
      let e2 = 0, vol = 0, einf = 0;
      for (let kk = 0; kk < grid.nz; kk++)
        for (let j = 0; j < grid.ny; j++)
          for (let i = 0; i < grid.nx; i++) {
            const e = sol[grid.idx(i, j, kk)]! - T(grid.xc[i]!, grid.yc[j]!, grid.zc[kk]!);
            const v = grid.volume(i, j, kk);
            e2 += e * e * v;
            vol += v;
            einf = Math.max(einf, Math.abs(e));
          }
      errs.push(Math.sqrt(e2 / vol));
      errsInf.push(einf);
    }
    console.log(`rung 0 MMS: L2 ${errs.map((e) => e.toExponential(2)).join(" ")} orders ${orders(errs).map((o) => o.toFixed(2)).join(" ")}; ` +
      `Linf orders ${orders(errsInf).map((o) => o.toFixed(2)).join(" ")}`);
    for (const o of orders(errs)) expect(o).toBeGreaterThan(1.85);
    for (const o of orders(errsInf)) expect(o).toBeGreaterThan(1.7);
  });
});

describe("rung 1: conjugate manufactured solution", () => {
  for (const { k1, k2, R } of [
    { k1: 400, k2: 0.6, R: 0 },
    { k1: 600, k2: 0.6, R: 0 },
    { k1: 400, k2: 0.6, R: 0.05 },
  ]) {
    it(`k ratio ${(k1 / k2).toFixed(0)}, contact R ${R}: second order in T and interface flux`, () => {
      // T_i = phi(y, z) g_i(x - a): continuous flux k_i g_i'(0) = 1, jump T2 - T1 = R phi at the
      // interface (heat crosses it in -x, so the +x side is hotter by R q). Nonzero source there.
      const a = 0.4, w = 3, c1 = 0.3, c2 = 0.2;
      const phi = (y: number, z: number) => 1 + 0.5 * Math.sin(2 * y) * Math.cos(1.5 * z);
      const lapPhi = (y: number, z: number) => -(4 + 2.25) * (phi(y, z) - 1);
      const g = (s: number) => (s < 0 ? 1 + s / k1 + c1 * (1 - Math.cos(w * s)) : 1 + R + s / k2 + c2 * (1 - Math.cos(w * s)));
      const g2 = (s: number) => (s < 0 ? c1 : c2) * w * w * Math.cos(w * s);
      const kOf = (x: number) => (x < a ? k1 : k2);
      const T = (x: number, y: number, z: number) => phi(y, z) * g(x - a);
      const Ty = (x: number, y: number, z: number) => Math.cos(2 * y) * Math.cos(1.5 * z) * g(x - a);
      const errs: number[] = [], errsInf: number[] = [], fluxErr: number[] = [];
      for (const m of [8, 16, 32]) {
        const grid = new Grid3(
          axisFaces([{ length: a, n: m, cluster: "end", beta: 1.2 }, { length: 1 - a, n: m, cluster: "start", beta: 1.2 }]),
          axisFaces([{ length: 1, n: m, cluster: "both", beta: 1 }]),
          uniformFaces(0, 1, m),
        );
        const mat = new Uint8Array(grid.n);
        paintBox(grid, mat, [a, 1, 0, 1, 0, 1], 1);
        const S = new Float64Array(grid.n);
        for (let kk = 0; kk < grid.nz; kk++)
          for (let j = 0; j < grid.ny; j++)
            for (let i = 0; i < grid.nx; i++) {
              const x = grid.xc[i]!, y = grid.yc[j]!, z = grid.zc[kk]!;
              S[grid.idx(i, j, kk)] = -kOf(x) * (lapPhi(y, z) * g(x - a) + phi(y, z) * g2(x - a));
            }
        const boundaries: BoundaryPatch[] = [
          { name: "x-", side: "x-", kind: "temperature", T },
          { name: "x+", side: "x+", kind: "temperature", T },
          { name: "y-", side: "y-", kind: "flux", q: (x, y, z) => -kOf(x) * Ty(x, y, z) },
          { name: "y+", side: "y+", kind: "flux", q: (x, y, z) => kOf(x) * Ty(x, y, z) },
          { name: "z-", side: "z-", kind: "temperature", T },
          { name: "z+", side: "z+", kind: "temperature", T },
        ];
        const { op, T: sol, res, audit } = solve({
          grid, mat, materials: [{ name: "solid", k: k1 }, { name: "fluid", k: k2 }],
          contacts: R > 0 ? [{ a: 0, b: 1, R }] : [], boundaries, sourceDensity: S,
        });
        expect(res.converged).toBe(true);
        expect(Math.abs(audit.closure)).toBeLessThan(1e-9);
        let e2 = 0, vol = 0, einf = 0;
        for (let kk = 0; kk < grid.nz; kk++)
          for (let j = 0; j < grid.ny; j++)
            for (let i = 0; i < grid.nx; i++) {
              const e = sol[grid.idx(i, j, kk)]! - T(grid.xc[i]!, grid.yc[j]!, grid.zc[kk]!);
              const v = grid.volume(i, j, kk);
              e2 += e * e * v;
              vol += v;
              einf = Math.max(einf, Math.abs(e));
            }
        // Interface heat flux in +x, face by face, vs -k1 dT/dx = -phi at the face centre.
        const iI = m; // first fluid cell
        let fe = 0, area = 0;
        for (let kk = 0; kk < grid.nz; kk++)
          for (let j = 0; j < grid.ny; j++) {
            const P = grid.idx(iI - 1, j, kk);
            const gF = op.gx[iI + (grid.nx + 1) * (j + grid.ny * kk)]!;
            const A = grid.dy[j]! * grid.dz[kk]!;
            const qNum = (gF * (sol[P]! - sol[P + 1]!)) / A;
            const qEx = -phi(grid.yc[j]!, grid.zc[kk]!);
            fe += (qNum - qEx) ** 2 * A;
            area += A;
          }
        errs.push(Math.sqrt(e2 / vol));
        errsInf.push(einf);
        fluxErr.push(Math.sqrt(fe / area));
      }
      console.log(`rung 1 k1/k2=${(k1 / k2).toFixed(0)} R=${R}: L2 orders ${orders(errs).map((o) => o.toFixed(2)).join(" ")}, ` +
        `Linf ${orders(errsInf).map((o) => o.toFixed(2)).join(" ")}, interface flux ${fluxErr.map((e) => e.toExponential(2)).join(" ")} ` +
        `orders ${orders(fluxErr).map((o) => o.toFixed(2)).join(" ")}`);
      for (const o of orders(errs)) expect(o).toBeGreaterThan(1.85);
      for (const o of orders(errsInf)) expect(o).toBeGreaterThan(1.7);
      for (const o of orders(fluxErr)) expect(o).toBeGreaterThan(1.7);
    });
  }
});
