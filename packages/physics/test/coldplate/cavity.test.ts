/**
 * Rung 7: lid-driven cavity, Re 1000 (f64 CPU reference). Recirculating flow with a closed domain
 * (no outlet: the pressure correction is pinned at one cell; before that fix the singular system gave
 * NaN). Reference: Botella & Peyret (1998), Computers & Fluids 27:421, spectral, psi_min =
 * -0.1189366 at (0.5308, 0.5652); Ghia, Ghia & Shin (1982) centreline u(y = 0.5) = -0.06080.
 * Grid: tanh-clustered at both walls, 2-D via symmetry planes in z.
 * Recorded 2026-11-25 (psi_min): 32 -0.114667, 64 -0.118121, 128 -0.118787 (errors 3.6%, 0.69%,
 * 0.13%; observed order ~2.4); u(0.5) at 128: -0.06193 (Ghia's 129^2 value is itself ~1% coarse).
 */
import { describe, expect, it } from "vitest";
import { FlowSolver } from "../../src/coldplate/flow";
import { Grid3, axisFaces, uniformFaces } from "../../src/coldplate/grid";

function cavity(m: number, Re: number) {
  const grid = new Grid3(axisFaces([{ length: 1, n: m, cluster: "both", beta: 1.5 }]), axisFaces([{ length: 1, n: m, cluster: "both", beta: 1.5 }]), uniformFaces(0, 0.1, 1));
  const s = new FlowSolver({
    grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 1 / Re,
    boundaries: [
      { name: "lid", side: "y+", kind: "wall", velocity: [1, 0, 0] },
      { name: "z-", side: "z-", kind: "symmetry" },
      { name: "z+", side: "z+", kind: "symmetry" },
    ],
  });
  const r = s.solve({ tol: 1e-9, maxOuter: 5000 });
  const u = s.vel[0]!;
  // Stream function psi = integral of u dy from the bottom wall, on x faces; its minimum.
  let psiMin = 0;
  for (let i = 1; i < grid.nx; i++) {
    let psi = 0;
    for (let j = 0; j < grid.ny; j++) {
      psi += u[i + (grid.nx + 1) * j]! * grid.dy[j]!;
      psiMin = Math.min(psiMin, psi);
    }
  }
  const ic = m / 2;
  let j = 0;
  while (grid.yc[j + 1]! < 0.5) j++;
  const w = (0.5 - grid.yc[j]!) / (grid.yc[j + 1]! - grid.yc[j]!);
  const uMid = (1 - w) * u[ic + (grid.nx + 1) * j]! + w * u[ic + (grid.nx + 1) * (j + 1)]!;
  return { converged: r.converged, psiMin, uMid };
}

describe("rung 7: lid-driven cavity, Re 1000", () => {
  it("psi_min converges to Botella & Peyret (within 1% at 64^2, error falls > 4x from 32^2)", () => {
    const ref = -0.1189366;
    const c32 = cavity(32, 1000), c64 = cavity(64, 1000);
    const e32 = Math.abs(c32.psiMin - ref), e64 = Math.abs(c64.psiMin - ref);
    console.log(`cavity Re 1000: psi_min ${c32.psiMin.toFixed(6)} ${c64.psiMin.toFixed(6)} (${ref}); u(0.5) ${c64.uMid.toFixed(5)} (Ghia -0.06080)`);
    expect(c32.converged && c64.converged).toBe(true);
    expect(e64 / Math.abs(ref)).toBeLessThan(0.01);
    expect(e32 / e64).toBeGreaterThan(4);
    expect(Math.abs(c64.uMid + 0.0608) / 0.0608).toBeLessThan(0.02);
  }, 120_000);
});
