import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { caseFloats, decodeCase, encodeCase, legForTube, restoreLeg, scenarioHeatFlux, scenarioTubes } from "../../src/edge";
import { Equilibrium } from "../../src/magnetics";
import { EXAMPLE_SOL, exampleGeqdsk } from "./example-machine";

const rd = (p: string) => readFileSync(fileURLToPath(new URL(p, import.meta.url)), "utf8");
const eq = Equilibrium.fromGeqdsk(exampleGeqdsk());
const tubes = scenarioTubes(eq, EXAMPLE_SOL, -1);

describe("SOL scenario on the example tokamak", () => {
  it("traces one tube per depth to the target, shorter further out", () => {
    expect(tubes.length).toBe(EXAMPLE_SOL.depthsMm.length);
    for (const t of tubes) expect(t.trace.end).toBe("wall");
    for (let i = 1; i < tubes.length; i++) expect(tubes[i].length).toBeLessThan(tubes[i - 1].length);
  });
  it("normalises the exponential q profile to the power into one divertor", () => {
    // integral over r of q(r) * 2 pi (R + a) / pitch = P_sep f_div
    let acc = 0;
    const dr = 1e-6;
    for (let r = 0; r < 20e-3; r += dr) acc += scenarioHeatFlux(EXAMPLE_SOL, r + dr / 2, 120e6) * dr;
    const P = (acc * 2 * Math.PI * (EXAMPLE_SOL.majorRadius + EXAMPLE_SOL.minorRadius)) / EXAMPLE_SOL.pitch;
    expect(P / (120e6 * EXAMPLE_SOL.fDiv)).toBeCloseTo(1, 4);
  });
  it("round-trips a solved leg through the bake record exactly enough to warm-start", () => {
    const H = new HydrogenRates(JSON.parse(rd("../plasma/fixtures/rates_deuterium.json")));
    const ar = impurityCooling(JSON.parse(rd("../plasma/fixtures/radas_ar_ne.json")).argon);
    const leg = legForTube(tubes[5], "traced", { Psep: 120e6, nsep: 1e20, cz: 0.004 }, H, ar, EXAMPLE_SOL, 80);
    const r = leg.solve();
    expect(r.converged).toBe(true);
    const rec = encodeCase(leg, leg.diagnostics(), true, EXAMPLE_SOL);
    expect(rec.length).toBe(caseFloats(80));
    const dec = decodeCase(rec, 80);
    expect(dec.scalars.converged).toBe(1);
    expect(dec.scalars.targetTemp).toBeCloseTo(leg.diagnostics().targetTemp, 3);
    const leg2 = legForTube(tubes[5], "traced", { Psep: 120e6, nsep: 1e20, cz: 0.004 }, H, ar, EXAMPLE_SOL, 80);
    restoreLeg(leg2, dec);
    // f32 round-off only: the restored state is (almost) steady already.
    const r2 = leg2.solve({ dt0: 1e-6 });
    expect(r2.converged).toBe(true);
    expect(r2.steps).toBeLessThan(40);
    expect(leg2.diagnostics().targetTemp / leg.diagnostics().targetTemp).toBeCloseTo(1, 4);
  });
});
