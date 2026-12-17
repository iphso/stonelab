import { describe, expect, it } from "vitest";
import { caseAxisymMMS } from "../thermal/cases.js";
import { evaluate2D, massFlowForVelocity, withDesign } from "../../src/blanket-thermal/index.js";
import { FLIBE_ROMATOSKI } from "../../src/thermal/materials.js";
import { loadMapFixture } from "./mapfixture.js";

describe("axisymmetric conduction core", () => {
  it("manufactured 2-D solution (curvilinear periodic band, k(T), film + flux faces) converges at 2nd order", () => {
    const r = [caseAxisymMMS(4, 32), caseAxisymMMS(8, 64), caseAxisymMMS(16, 128)];
    expect(r[0].maxAbsK / r[1].maxAbsK).toBeGreaterThan(3.5);
    expect(r[1].maxAbsK / r[2].maxAbsK).toBeGreaterThan(3.5);
    expect(r[2].maxAbsK).toBeLessThan(0.01);
    for (const x of r) expect(Math.abs(x.energyResidual)).toBeLessThan(1e-9);
  });
});

const perStation = (r: ReturnType<typeof evaluate2D>, N: number) => {
  const stOf = (j: number) => (j < N ? N + j : 2 * N - 1 - j);
  let m = 0;
  for (let j = 0; j < 2 * N; j++) m = Math.max(m, Math.abs(r.stations.inconelPeakK[j] - r.oneD.stations.inconelPeakK[stOf(j)]), Math.abs(r.stations.wFaceK[j] - r.oneD.stations.wFaceK[stOf(j)]));
  return m;
};

describe("2-D field vs the 1-D model", () => {
  it("agrees station by station in the planar, poloidally uniform limit", () => {
    const s = 1000, sh = { R0: 3.33 * s, a: 1.13 * s, kappa: 1, delta: 0 };
    const d = withDesign({ shape: sh, heating: { mode: "density" }, heatingDecayLengthM: Infinity, surfaceHeat: { kind: "fixed", MWm2: 0.2 },
      channel: { massFlowKgS: massFlowForVelocity(2, 3.33, 0.02, FLIBE_ROMATOSKI.rho(800)) * s * s, flowSplit: "equal-mass" } });
    expect(perStation(evaluate2D(d, { cellsPerCm: 4, exportGrid: null }), 96)).toBeLessThan(0.3);
    expect(perStation(evaluate2D(d, { cellsPerCm: 16, exportGrid: null }), 96)).toBeLessThan(0.08);
  });
});

describe("2-D field on the example heating map (make-example-map.ts)", () => {
  const fx = loadMapFixture();
  const r = evaluate2D(fx.design, { map: fx.map });
  it("closes the energy balance", () => expect(Math.abs(r.energy.relResidual)).toBeLessThan(1e-10));
  it("has no warnings beyond the 1-D ones", () => expect(r.warnings.filter((w) => w.includes("2-D") || w.includes("coupling"))).toEqual([]));
  it("exports a drawable field consistent with the peaks", () => {
    const f = r.field!;
    let n = 0, mx = -Infinity;
    for (let k = 0; k < f.T.length; k++) if (!Number.isNaN(f.T[k])) { n++; mx = Math.max(mx, f.T[k]); }
    expect(n).toBeGreaterThan(1000);
    expect(mx).toBeLessThanOrEqual(r.peaks.w.K + 1e-6);
    expect(mx).toBeGreaterThan(r.peaks.inconelInner.K - 10);
  });
  it("runs interactively once warm", () => {
    evaluate2D(fx.design, { map: fx.map });
    const t = performance.now();
    for (let i = 0; i < 3; i++) evaluate2D(fx.design, { map: fx.map });
    expect((performance.now() - t) / 3).toBeLessThan(400);
  });
});
