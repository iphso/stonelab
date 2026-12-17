// Kinetic atoms on the GPU coupled to a flux tube (TubeNeutralCoupling.stepAsync): the same slab as
// test/neutrals/kinetic-coupling.test.ts with 100x the histories. The hand-off stays exact, the fixed point stays
// deterministic, its residual floor falls with the Monte Carlo noise, and the answer agrees with the CPU coupling.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { HydrogenRates } from "../../../src/atomic";
import { Leg1D } from "../../../src/edge";
import { polygon } from "../../../src/numeric";
import { NeutralGrid2D, TubeNeutralCoupling, type CoupledTube } from "../../../src/neutrals";
import { GpuKinetic } from "../../../src/neutrals/kinetic-gpu";

const fx = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const H = new HydrogenRates(JSON.parse(readFileSync(fx("../../plasma/fixtures/rates_deuterium.json"), "utf8")));
let device: GPUDevice;

describe("kinetic atoms on the GPU coupled to a tube", () => {
  beforeAll(async () => {
    ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
  });
  const grid = new NeutralGrid2D({ R0: 1, R1: 2, Z0: -1, Z1: 0, nR: 20, nZ: 20, wall: polygon([1, 2, 2, 1], [-1, -1, 0, 0]) });
  const L = 20;
  const path = (s: number) => ({ R: 1.3 + 0.4 * (s / L), Z: -0.2 - 0.75 * (s / L) });
  const make = () => {
    const leg = new Leg1D({ length: L, nCells: 50, qUpstream: 2e8, nUpstream: 3e19, hydrogen: H, twoTemperature: true, sheathModel: "kinetic" });
    leg.solve({ maxSteps: 6000 });
    return { leg, path, B: () => 2, dPsi: 1e-3 };
  };
  const run = async (iters: number, histories: number, seed = 1, gpu = true) => {
    const t = make(), gk = new GpuKinetic(device, grid);
    const cpl = new TubeNeutralCoupling(grid, [t], { backgroundLoss: () => 50, relax: 0.5, kinetic: { histories, seed } });
    const rs = [];
    const solveTube = (tt: CoupledTube) => { tt.leg.solve({ dt0: 1e-6, maxSteps: 8000 }); };
    for (let it = 0; it < iters; it++) rs.push(gpu ? await cpl.stepAsync(solveTube, (_g, inp) => gk.solve(inp)) : cpl.step(solveTube));
    gk.destroy();
    return { t, cpl, rs };
  };

  it("hands off exactly and converges to a lower floor with 100x the histories", async () => {
    const { t, cpl, rs } = await run(26, 150000);
    const r = rs[rs.length - 1], ks = cpl.lastKinetic!;
    expect(r.recycled / (0.99 * r.targetFluxes[0])).toBeCloseTo(1, 9);
    expect(Math.abs(r.neutral.balance.residual) / r.neutral.balance.source).toBeLessThan(1e-14);
    expect(ks.balance.truncated / ks.balance.source).toBeLessThan(1e-10);
    const res = rs.map((x) => x.residual!);
    console.log(JSON.stringify({ residuals: res.map((x) => +x.toExponential(2)), Tt: t.leg.diagnostics().targetTemp }));
    // CPU at 1500 histories floors at ~1e-3; the floor scales ~1/sqrt(histories).
    expect(Math.min(...res.slice(-5))).toBeLessThan(1e-4);
    expect(r.ionisedTubes / ks.balance.ionised).toBeCloseTo(1, 3);
    const again = await run(3, 150000), first = await run(3, 150000);
    expect(Array.from(again.t.leg.u)).toEqual(Array.from(first.t.leg.u));
  }, 600_000);

  it("agrees with the CPU coupling (target T_e, n_e) within the seed spread", async () => {
    const out: Record<string, number[]> = { gpuT: [], gpuN: [], cpuT: [], cpuN: [] };
    for (const seed of [1, 2, 3]) {
      const g = await run(12, 150000, seed);
      out.gpuT.push(g.t.leg.diagnostics().targetTemp); out.gpuN.push(g.t.leg.diagnostics().targetDensity);
    }
    for (const seed of [1, 2]) {
      const c = await run(12, 4000, seed, false);
      out.cpuT.push(c.t.leg.diagnostics().targetTemp); out.cpuN.push(c.t.leg.diagnostics().targetDensity);
    }
    console.log(JSON.stringify(out));
    const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
    const spread = (a: number[]) => Math.max(...a) - Math.min(...a);
    // The GPU's seed spread is ~10x smaller than the CPU's; the two means agree within the CPU spread + 2%.
    expect(Math.abs(mean(out.gpuT) / mean(out.cpuT) - 1)).toBeLessThan(0.02 + spread(out.cpuT) / mean(out.cpuT));
    expect(Math.abs(mean(out.gpuN) / mean(out.cpuN) - 1)).toBeLessThan(0.02 + spread(out.cpuN) / mean(out.cpuN));
    expect(spread(out.gpuT) / mean(out.gpuT)).toBeLessThan(0.02);
  }, 900_000);
});
