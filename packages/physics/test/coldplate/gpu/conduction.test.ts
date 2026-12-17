/**
 * GPU conduction (f32 MG-PCG inside f64 refinement) against the f64 CPU reference, and the
 * precision experiment behind it: what a single f32 solve gets wrong with absolute temperatures
 * vs temperatures relative to the coolant, and what the f64 refinement passes recover.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { assembleConduction, auditEnergy, relativeRhs } from "../../../src/coldplate/conduction";
import { GpuConduction } from "../../../src/coldplate/gpuConduction";
import { buildMg, strengthSemi } from "../../../src/stencil/mg";
import { pcg } from "../../../src/stencil/krylov";
import { skivedSection } from "../fixtures";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("GPU conduction", () => {
  for (const q of [5e5, 1e4]) {
    it(`skived section, heater ${q / 1e4} W/cm^2: refinement reaches the f64 solution; f32 alone vs absolute/relative storage`, async () => {
      const p = skivedSection({ q });
      const op = assembleConduction(p);
      const Tref = 300;
      const bRel = relativeRhs(op, Tref);
      // f64 reference.
      const ref = new Float64Array(op.grid.n);
      const mg = buildMg(op, { coarse: "series", semi: strengthSemi(0.25) });
      // The f64 residual floor here is ~7e-12 of ||b|| (cancellation in copper rows: |A||theta| >> |b|).
      const r64 = pcg(op, bRel, ref, { tol: 2e-11, precond: mg.precond });
      expect(r64.converged).toBe(true);
      let rise = 0;
      for (const v of ref) rise = Math.max(rise, v);

      const gpu = new GpuConduction(device, op, { innerTol: 1e-5 });
      const report = (name: string, T: ArrayLike<number>, offset: number) => {
        let err = 0;
        for (let c = 0; c < ref.length; c++) err = Math.max(err, Math.abs(T[c]! + offset - Tref - ref[c]!));
        const theta = Float64Array.from(T as ArrayLike<number>, (v) => v + offset - Tref);
        const a = auditEnergy(op, theta, Tref);
        console.log(`  ${name}: max |T - T64| ${err.toExponential(2)} K (peak rise ${rise.toFixed(3)} K), closure ${a.closure.toExponential(2)}, worst cell ${a.maxCellImbalance.toExponential(2)}`);
        return { err, a };
      };
      console.log(`q = ${q} W/m^2, ${op.grid.n} cells, ${gpu.levels.length} levels; CPU f64 MG-PCG ${r64.iterations} its`);
      // One f32 solve, absolute temperatures: rhs = b.
      const abs = await gpu.solveF32(Float32Array.from(op.b), 1e-7);
      const A = report(`f32 absolute (${abs.iterations} its)`, abs.x, 0);
      // One f32 solve relative to the coolant: rhs = b - g_b Tref.
      const rel = await gpu.solveF32(Float32Array.from(bRel), 1e-7);
      const R = report(`f32 relative (${rel.iterations} its)`, rel.x, Tref);
      // f64 refinement.
      const theta = new Float64Array(op.grid.n);
      const st = await gpu.solve(bRel, theta, { tol: 2e-11 });
      console.log(`  refinement: residual ${st.history.map((h) => h.toExponential(1)).join(" -> ")}, inner its ${st.inner.join(",")}, ${st.ms.toFixed(0)} ms`);
      const F = report("refined", theta, Tref);
      expect(F.err).toBeLessThan(1e-9 * rise);
      expect(Math.abs(F.a.closure)).toBeLessThan(1e-10);
      expect(R.err).toBeLessThanOrEqual(A.err);
      for (const its of st.inner) expect(its).toBeLessThan(40);
    });
  }
});
