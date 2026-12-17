import { describe, expect, it } from "vitest";
import { bandVolume, contourArea, millerContour } from "../../src/blanket-thermal/geometry.js";
import { defaultDesign, evaluate, withDesign } from "../../src/blanket-thermal/model.js";

describe("blanket geometry", () => {
  it("circular torus: area and offset-band volume are exact", () => {
    const sh = { R0: 3, a: 1, kappa: 1, delta: 0 };
    const c = millerContour(sh, 0, 2 * Math.PI, 2000);
    expect(contourArea(c) / (4 * Math.PI ** 2 * 3 * 1)).toBeCloseTo(1, 12);
    const v = bandVolume(c, 0.02, 0.05), exact = 2 * Math.PI * 3 * Math.PI * (1.05 ** 2 - 1.02 ** 2);
    expect(v / exact).toBeCloseTo(1, 12);
  });
});

describe("blanket thermal model", () => {
  const base = evaluate(defaultDesign());
  it("closes the global energy balance", () => expect(Math.abs(base.energy.relResidual)).toBeLessThan(1e-12));
  it("mixed outlet equals the total heat into the channel", () => {
    const d = defaultDesign();
    expect(base.coolant.outletK).toBeCloseTo(d.channel.inletK + (base.energy.toChannelMW * 1e6) / (d.channel.massFlowKgS * 2386), 9);
  });
  it("no heat -> everything at the inlet temperature", () => {
    const r = evaluate(withDesign({ fusionPowerMW: 0, surfaceHeat: { kind: "fixed", MWm2: 0 }, outerBoundary: { kind: "adiabatic" } }));
    expect(r.peaks.wK).toBeCloseTo(800, 9);
    expect(r.coolant.outletK).toBeCloseTo(800, 9);
  });
  it("is converged in the number of stations", () => {
    const fine = evaluate(withDesign({ stationsPerBranch: 384 }));
    expect(Math.abs(base.peaks.inconelK - fine.peaks.inconelK)).toBeLessThan(0.05);
    expect(Math.abs(base.coolant.outletK - fine.coolant.outletK)).toBeLessThan(1e-3);
  });
  it("equal-dp split balances the branch pressure drops", () => {
    const h = base.hydraulics;
    const dp0 = h.dpFrictionPa[0] + h.dpMinorPa[0], dp1 = h.dpFrictionPa[1] + h.dpMinorPa[1];
    expect(Math.abs(dp0 - dp1) / dp0).toBeLessThan(1e-6);
  });
  it("scales nuclear heating with fusion power", () => {
    const r = evaluate(withDesign({ fusionPowerMW: defaultDesign().fusionPowerMW / 2 }));
    expect(r.derived.layerHeatingMW.fw).toBeCloseTo(base.derived.layerHeatingMW.fw / 2, 9);
  });
  it("evaluates in well under 10 ms", () => {
    const d = defaultDesign();
    for (let i = 0; i < 50; i++) evaluate(d);
    const t = performance.now();
    for (let i = 0; i < 200; i++) evaluate(d);
    expect((performance.now() - t) / 200).toBeLessThan(10);
  });
});
