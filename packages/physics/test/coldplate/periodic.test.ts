// Periodic (cyclic) boundaries and streamwise-periodic driving.
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces, paintBox, type Segment } from "../../src/coldplate/grid";
import { FlowSolver } from "../../src/coldplate/flow";
import { assembleEnergy, auditEnergyBalance, solveEnergy } from "../../src/coldplate/energy";

describe("flow: periodic boundaries", () => {
  it("plane Poiseuille, periodic along the flow at a fixed mass flow: dp/dx = 12 mu U / H^2", () => {
    const H = 1, L = 2, mu = 0.05, rho = 1, U = 1;
    const grid = new Grid3(axisFaces([{ length: L, n: 6 }]), axisFaces([{ length: H, n: 24, cluster: "both", beta: 1.3 }]), axisFaces([{ length: 1, n: 1 }]));
    const s = new FlowSolver({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
      boundaries: [{ name: "zlo", side: "z-", kind: "symmetry" }, { name: "zhi", side: "z+", kind: "symmetry" }],
      periodic: [true, false, false],
      drive: { axis: 0, massFlow: rho * U * H * 1 },
    });
    const r = s.solve({ tol: 1e-10, maxOuter: 3000 });
    expect(r.converged).toBe(true);
    expect(s.periodicMassFlow()).toBeCloseTo(1, 8);
    expect(Math.abs(s.gradP / ((12 * mu * U) / H ** 2) - 1)).toBeLessThan(0.01);
    // Streamwise uniform: every x face carries the same profile.
    const u = s.vel[0]!;
    for (let j = 0; j < grid.ny; j++) expect(u[3 + 7 * j]).toBeCloseTo(u[7 * j]!, 9);
  });

  it("a periodic cross-stream axis behaves like an unbounded direction (no walls there)", () => {
    // Flow along x between walls in y, periodic in z: the same Poiseuille profile as with symmetry in z.
    const H = 1, mu = 0.05, rho = 1, U = 1;
    const mk = (per: boolean) => {
      const grid = new Grid3(axisFaces([{ length: 1, n: 4 }]), axisFaces([{ length: H, n: 16 }]), axisFaces([{ length: 1, n: 4 }]));
      const s = new FlowSolver({
        grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
        boundaries: per ? [] : [{ name: "zlo", side: "z-", kind: "symmetry" }, { name: "zhi", side: "z+", kind: "symmetry" }],
        periodic: [true, false, per],
        drive: { axis: 0, massFlow: rho * U * H * 1 },
      });
      expect(s.solve({ tol: 1e-10, maxOuter: 3000 }).converged).toBe(true);
      return s.gradP;
    };
    expect(mk(true)).toBeCloseTo(mk(false), 8);
  });

  it("periodic heated channel (uniform flux on both walls): Nu = 8.235, rise per period = Q / (m cp), closure to round-off", () => {
    const H = 1, L = 2, mu = 0.05, rho = 1, U = 1, cp = 1, k = 0.05, q = 1, ny = 32;
    const grid = new Grid3(axisFaces([{ length: L, n: 6 }]), axisFaces([{ length: H, n: ny }]), axisFaces([{ length: 1, n: 1 }]));
    const flow = new FlowSolver({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
      boundaries: [{ name: "zlo", side: "z-", kind: "symmetry" }, { name: "zhi", side: "z+", kind: "symmetry" }],
      periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * H },
    });
    flow.solve({ tol: 1e-11, maxOuter: 3000 });
    const op = assembleEnergy({
      flow, cp, Tin: 300,
      conduction: { grid, mat: new Uint8Array(grid.n), materials: [{ name: "f", k }], boundaries: [{ name: "lo", side: "y-", kind: "flux", q }, { name: "hi", side: "y+", kind: "flux", q }] },
    });
    const { T } = solveEnergy(op, { scheme: "vanleer" });
    expect(op.level.jump).toBeCloseTo((2 * q * L) / (rho * U * H * cp), 10);
    expect(Math.abs(auditEnergyBalance(op, T).closure)).toBeLessThan(1e-12);
    const u = flow.vel[0]!, i = 3;
    let sU = 0, sUT = 0;
    for (let j = 0; j < ny; j++) { const uc = 0.5 * (u[i + 7 * j]! + u[i + 1 + 7 * j]!); sU += uc * grid.dy[j]!; sUT += uc * grid.dy[j]! * T[i + 6 * j]!; }
    const Tb = sUT / sU, Tw = T[i]! + (q * 0.5 * grid.dy[0]!) / k;
    expect(Tb).toBeCloseTo(300 + ((2 * q) / (rho * U * H * cp)) * grid.xc[i]!, 5); // bulk Tin at the periodic plane
    expect(Math.abs((q * 2 * H) / (k * (Tw - Tb)) / 8.2353 - 1)).toBeLessThan(0.002);
  });

  it("conjugate: square duct in a conducting wall (H1), one periodic segment: fRe 14.23 and Nu_H1 3.608", () => {
    const H = 1, shell = 0.1, rho = 1, mu = 0.1, U = 1, cp = 1, kf = 0.01, q = 1, m = 24;
    const cross: Segment[] = [{ length: shell, n: 2 }, { length: H, n: m, cluster: "both", beta: 1.2 }, { length: shell, n: 2 }];
    const grid = new Grid3(axisFaces([{ length: 0.5, n: 3 }]), axisFaces(cross), axisFaces(cross));
    const mat = new Uint8Array(grid.n).fill(1);
    paintBox(grid, mat, [0, 0.5, shell, shell + H, shell, shell + H], 0);
    const flow = new FlowSolver({
      grid, fluid: Uint8Array.from(mat, (v) => (v === 0 ? 1 : 0)), rho, mu, boundaries: [],
      periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * H * H },
    });
    expect(flow.solve({ tol: 1e-10, maxOuter: 4000 }).converged).toBe(true);
    const fRe = ((flow.gradP * H) / (2 * rho * U * U)) * ((rho * U * H) / mu);
    const walls = ["y-", "y+", "z-", "z+"] as const;
    const op = assembleEnergy({
      conduction: { grid, mat, materials: [{ name: "fluid", k: kf }, { name: "wall", k: [1e-9, 1e3, 1e3] }], boundaries: walls.map((side) => ({ name: side, side, kind: "flux" as const, q })) },
      flow, cp, Tin: 0,
    });
    const { T } = solveEnergy(op, { scheme: "vanleer" });
    expect(Math.abs(auditEnergyBalance(op, T).closure)).toBeLessThan(1e-10);
    const J: number[] = [];
    for (let j = 0; j < grid.ny; j++) if (grid.yc[j]! > shell && grid.yc[j]! < shell + H) J.push(j);
    const u = flow.vel[0]!, i = 1;
    let num = 0, den = 0;
    for (const k of J) for (const j of J) {
      const uc = 0.5 * (u[i + 4 * (j + grid.ny * k)]! + u[i + 1 + 4 * (j + grid.ny * k)]!), A = grid.dy[j]! * grid.dz[k]!;
      num += uc * T[grid.idx(i, j, k)]! * A; den += uc * A;
    }
    let s = 0, cnt = 0;
    const jl = J[0]! - 1, jh = J[J.length - 1]! + 1;
    for (const k of J) for (const j of [jl, jh]) { s += T[grid.idx(i, j, k)]! * grid.dz[k]!; cnt += grid.dz[k]!; }
    for (const j of J) for (const k of [jl, jh]) { s += T[grid.idx(i, j, k)]! * grid.dy[j]!; cnt += grid.dy[j]!; }
    const qw = (q * 4 * (H + 2 * shell)) / (4 * H);
    const Nu = (qw * H) / (kf * (s / cnt - num / den));
    console.log(`periodic square duct H1, m ${m}: fRe ${fRe.toFixed(4)} (14.227), Nu_H1 ${Nu.toFixed(4)} (3.608)`);
    expect(Math.abs(fRe / 14.227 - 1)).toBeLessThan(0.01);
    expect(Math.abs(Nu / 3.608 - 1)).toBeLessThan(0.01);
  }, 120_000);
});
