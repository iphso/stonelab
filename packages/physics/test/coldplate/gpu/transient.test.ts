/**
 * Time-accurate GPU SIMPLEC (implicit Euler, GpuSimplec `dt` + `step()`): the 2-D Taylor-Green vortex
 * in [0, pi]^2 with slip walls, u = sin x cos y, v = -cos x sin y, an exact Navier-Stokes solution
 * whose kinetic energy decays as exp(-4 nu t) (the nonlinear term is balanced by the pressure, so this
 * exercises the transient pressure-velocity coupling). nu = 0.01, t = 1.
 * Recorded (2026-11-29): KE error -0.058% (32^2), -0.007% (64^2) at dt 0.01; -0.057% at dt 0.04, 32^2
 * (the implicit-Euler error of the decay rate, O(nu^2 dt), is far below the spatial error here).
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { FlowSolver } from "../../../src/coldplate/flow";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";
import { Grid3, uniformFaces } from "../../../src/coldplate/grid";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

async function taylorGreen(N: number, dt: number, T: number, nu: number, timeScheme: "euler" | "bdf2" = "euler"): Promise<number> {
  const g = new Grid3(uniformFaces(0, Math.PI, N), uniformFaces(0, Math.PI, N), uniformFaces(0, 0.1, 1));
  const sides = ["x-", "x+", "y-", "y+", "z-", "z+"] as const;
  const flow = new FlowSolver({ grid: g, fluid: new Uint8Array(g.n).fill(1), rho: 1, mu: nu, boundaries: sides.map((s) => ({ name: s, side: s, kind: "symmetry" as const })) });
  const u = flow.vel[0]!, v = flow.vel[1]!;
  for (let j = 0; j < N; j++) for (let i = 0; i <= N; i++) u[i + (N + 1) * j] = Math.sin(g.xf[i]!) * Math.cos(g.yc[j]!);
  for (let j = 0; j <= N; j++) for (let i = 0; i < N; i++) v[i + N * j] = -Math.cos(g.xc[i]!) * Math.sin(g.yf[j]!);
  const ke = () => { let s = 0; for (const x of u) s += x * x; for (const x of v) s += x * x; return s; };
  const ke0 = ke();
  const gs = new GpuSimplec(device, flow, { dt, alphaU: 1, timeScheme });
  for (let t = 0; t < T - 1e-12; t += dt) await gs.step({ tol: 1e-6, maxOuter: 60 });
  await gs.download();
  return ke() / ke0 / Math.exp(-4 * nu * T) - 1;
}

describe.skipIf(!hasGpu)("GPU SIMPLEC, time-accurate", () => {
  it("Taylor-Green vortex: KE decay to 0.1%, converging with the grid", async () => {
    const e32 = await taylorGreen(32, 0.02, 1, 0.01), e64 = await taylorGreen(64, 0.02, 1, 0.01);
    console.log(`Taylor-Green KE error ${(e32 * 100).toFixed(3)}% (32^2), ${(e64 * 100).toFixed(3)}% (64^2)`);
    expect(Math.abs(e32)).toBeLessThan(1e-3);
    expect(Math.abs(e64)).toBeLessThan(Math.abs(e32) / 3);
  }, 120_000);

  it("Taylor-Green at nu dt 0.02 (time error visible): implicit Euler first order, BDF2 second order", async () => {
    const e = async (dt: number, sch: "euler" | "bdf2") => Math.abs(await taylorGreen(64, dt, 2, 0.1, sch));
    const [e1, e2, b1, b2] = [await e(0.2, "euler"), await e(0.1, "euler"), await e(0.2, "bdf2"), await e(0.1, "bdf2")];
    console.log(`Taylor-Green nu 0.1, t 2, 64^2: |KE error| Euler ${(e1 * 100).toFixed(3)}% / ${(e2 * 100).toFixed(3)}% (dt 0.2 / 0.1), BDF2 ${(b1 * 100).toFixed(4)}% / ${(b2 * 100).toFixed(4)}%`);
    expect(e1 / e2).toBeGreaterThan(1.7);
    expect(b1).toBeLessThan(e1 / 5);
    expect(b2).toBeLessThan(e2 / 5);
  }, 120_000);
});
