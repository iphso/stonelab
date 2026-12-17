/**
 * Whole-plate coupled CHT (cases/parallelPlate.ts): a small copper plate, 6 channels, inline (I) ports,
 * water 0.01 L/min with mu(T), k(T), one heater centred on the plate. Checks properties that hold for
 * any correct solution: the flow split is mirror-symmetric (the geometry is), all of it reaches the
 * channels, the energy balance closes in f64 and the hottest heater face is above the outlet bulk.
 * The energy solve on this recirculating-header flow is the case that needed the Newton-Krylov phase.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { parallelPlate, plateMetrics } from "../../../src/coldplate/cases/parallelPlate";
import { solveChtGpu, waterConductivity, waterViscosity } from "../../../src/coldplate/cht";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("parallel-channel plate", () => {
  // Port Re ~55: below the symmetry-breaking of the jet entering the header (a centred jet into a
  // wider chamber attaches to one side above a critical Re -- at 0.3 L/min, port Re ~1700, the steady
  // solver wanders between the two mirror states), so the split must be symmetric.
  it("I ports, 6 channels, 0.01 L/min: symmetric split, conservative, closes", async () => {
    const lCh = 30e-3, Lh = 5e-3, wall = 2e-3;
    const p = parallelPlate({
      nCh: 6, wCh: 1e-3, wFin: 1e-3, hCh: 2e-3, lCh, base: 2e-3, lid: 1.5e-3, sideWall: 2e-3,
      header: { length: Lh }, endWall: wall, ports: "I", portLength: 4e-3, portTube: 10e-3,
      metal: { name: "copper", k: 390 }, coolant: { name: "water", rho: 998, cp: 4182, k: waterConductivity, mu: waterViscosity },
      flowRate: 0.01e-3 / 60, Tin: 298.15,
      heaters: [{ rect: [wall + Lh + 5e-3, wall + Lh + 25e-3, 0, 1], power: 10 }],
      cells: { ch: 5, fin: 3, x: 36, header: 8, base: 4, depth: 8, lid: 3, tube: 8 },
    });
    const t0 = performance.now();
    const r = await solveChtGpu(device, p);
    const m = plateMetrics(p, r.flow.vel, r.flow.p, r.T);
    const q = m.channelFlow, tot = q.reduce((a, b) => a + b, 0);
    console.log(`${p.grid.n} cells, ${((performance.now() - t0) / 1e3).toFixed(1)} s, ${r.couplings} couplings; split ${q.map((v) => (v / (tot / q.length)).toFixed(4)).join(" ")}; dp ${m.dp.toFixed(1)} Pa; heater max ${(m.heaterMax - 273.15).toFixed(2)} C; closure ${r.audit.closure.toExponential(1)}`);
    for (let k = 0; k < 3; k++) expect(Math.abs(q[k]! - q[5 - k]!) / (tot / 6)).toBeLessThan(2e-3);
    expect(Math.abs(tot / p.spec.flowRate - 1)).toBeLessThan(1e-6);
    expect(Math.abs(r.audit.closure)).toBeLessThan(1e-9);
    expect(m.heaterMax).toBeGreaterThan(m.outletBulk);
    expect(r.dT).toBeLessThan(1e-2);
  }, 300_000);
});
