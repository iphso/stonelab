// Momentum convection on cut cells (FlowSolver.momentum, scheme "linearUpwind"): the free vortex
// u_theta = Gam / r between two cylinders that cut the Cartesian cells is an exact, lossless Euler
// flow. Put in the discrete momentum equations (mu ~ 0), the residual force on each node times its
// velocity is the scheme's spurious power. Linear upwind, central beside closed faces, does no net
// work. Van Leer's limiter dissipated (rung 21's turbulent bend lost twice OpenFOAM's total pressure
// through it) while convection read a cut-wall-closed face as the wall's 0; with the closed face read as
// its open neighbours (FlowSolver.closedFaceConvection, 2026-12-16) almost all of that is gone.
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces } from "../../src/coldplate/grid";
import { FlowSolver, schemeFlag } from "../../src/coldplate/flow";
import { cutCellApertures, cylinderMesh } from "../../src/coldplate/geometry";

function spuriousPower(scheme: "vanleer" | "linearUpwind", closedFaceConvection = true): number {
  const ri = 0.072, ro = 0.112, R = 116, h = 4, rho = 1000, Gam = 0.0092;
  const n = Math.round((2 * R) / h);
  const faces = axisFaces([{ length: 2 * R, n }], -R).map((v) => v * 1e-3);
  const grid = new Grid3(faces, faces, axisFaces([{ length: h, n: 1 }]).map((v) => v * 1e-3));
  const outer = cylinderMesh(2, -5, h + 5, 0, 0, ro * 1e3, 720), inner = cylinderMesh(2, -5, h + 5, 0, 0, ri * 1e3, 720);
  const cut = cutCellApertures(grid, () => true, [outer, inner], 1e-3, 8, 0.02, [true, false]);
  const flow = new FlowSolver({
    grid, fluid: cut.fluid, rho, mu: 1e-12, apert: cut.apert, vfrac: cut.vfrac,
    boundaries: [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
  });
  flow.closedFaceConvection = closedFaceConvection;
  const { nx, ny } = grid;
  for (const a of [0, 1]) {
    const v = flow.vel[a]!, d0 = a === 0 ? nx + 1 : nx, d1 = a === 0 ? ny : ny + 1;
    for (let j = 0; j < d1; j++)
      for (let i = 0; i < d0; i++) {
        const f = i + d0 * j;
        if (!(cut.apert[a][f]! > 0)) continue;
        let sum = 0, m = 0;
        for (let q = 0; q < 16; q++) {
          const t = (q + 0.5) / 16;
          const x = a === 0 ? faces[i]! : faces[i]! + t * (faces[i + 1]! - faces[i]!), y = a === 0 ? faces[j]! + t * (faces[j + 1]! - faces[j]!) : faces[j]!;
          const r2 = x * x + y * y;
          if (r2 <= ri * ri || r2 >= ro * ro) continue;
          sum += a === 0 ? (-Gam * y) / r2 : (Gam * x) / r2;
          m++;
        }
        v[f] = m ? sum / m : 0;
      }
  }
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) flow.p[grid.idx(i, j, 0)] = (-rho * Gam * Gam) / (2 * (grid.xc[i]! ** 2 + grid.yc[j]! ** 2));
  const work = (flow as unknown as { work: { aP: Float64Array; aN: Float64Array; bS: Float64Array; nb: Int32Array }[] }).work;
  let P = 0;
  for (const a of [0, 1]) {
    flow.momentum(a, 1, 1, 0, schemeFlag(scheme));
    const { aP, aN, bS, nb } = work[a]!, v = flow.vel[a]!;
    for (let f = 0; f < aP.length; f++) {
      if (!(aP[f]! > 0)) continue;
      let r = bS[f]! - aP[f]! * v[f]!;
      for (let m = 0; m < 6; m++) if (aN[6 * f + m]) r += aN[6 * f + m]! * v[nb[6 * f + m]!]!;
      P += r * v[f]!;
    }
  }
  const U = Gam / 0.092;
  return P / (rho * U ** 3 * (ro - ri) * h * 1e-3); // per rho U^3 x cross-section
}

describe("flow: convection of a free vortex on cut cells", () => {
  it("linear upwind does no net work; van Leer's did through the closed faces' 0", () => {
    const lu = spuriousPower("linearUpwind"), vl = spuriousPower("vanleer"), vlZero = spuriousPower("vanleer", false);
    expect(vlZero).toBeLessThan(-0.5);
    expect(Math.abs(vl)).toBeLessThan(0.1); // -0.073 (-2.48 with the 0)
    expect(Math.abs(lu)).toBeLessThan(0.02);
  });
});
