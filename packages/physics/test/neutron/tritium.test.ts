// Tank tritium transport (src/neutron/tritium.ts) on a synthetic breeding map: mass balance
// on both tank flows, the well-mixed limit, the channel routing and the flow cache.
import { describe, expect, it } from "vitest";
import { BlanketGeometry, REGIONS } from "../../src/neutron/geometry";
import { clearTankFlowCache, tritiumField, type TritiumOptions } from "../../src/neutron/tritium";

const geom = new BlanketGeometry();
const bb = geom.blanket, mapCm = 4;
const grid = { r0: bb.rmin, z0: bb.zmin, h: mapCm, nr: Math.ceil((bb.rmax - bb.rmin) / mapCm), nz: Math.ceil((bb.zmax - bb.zmin) / mapCm) };
// tritium per source neutron: falls off over 20 cm from the vessel, a slice of it in the channel
const map = new Float64Array(2 * grid.nr * grid.nz);
const vvTh = geom.layerEdges[geom.layerEdges.length - 1]!;
const BL = REGIONS.indexOf("blanket"), CH = REGIONS.indexOf("channel");
for (let j = 0; j < grid.nz; j++) for (let i = 0; i < grid.nr; i++) {
  const R = grid.r0 + (i + 0.5) * mapCm, Z = grid.z0 + (j + 0.5) * mapCm, reg = geom.region(R, Z);
  const vol = 2 * Math.PI * R * mapCm * mapCm;
  if (reg === BL) map[2 * (j * grid.nr + i) + 1] = 1e-9 * vol * Math.exp(-(geom.distance(R, Z) - vvTh) / 20);
  if (reg === CH) map[2 * (j * grid.nr + i) + 1] = 3e-9 * vol;
}
const S = 1.86e20; // n/s, about 525 MW of DT
const run = (o: Partial<TritiumOptions>) => tritiumField(geom, grid, map, S, { coarsen: 2, T: 850, ...o });

describe("tank tritium transport", () => {
  clearTankFlowCache();
  const rans = run({});
  it("RANS (series): exact continuity, production = outlet + permeation", () => {
    expect(rans.flowModel).toBe("rans");
    expect(rans.flowInfo!.converged).toBe(true);
    expect(rans.flowInfo!.divergence).toBeLessThan(1e-11);
    expect(Math.abs(rans.balance)).toBeLessThan(1e-9);
    expect(rans.channelPerS).toBeGreaterThan(0);
    // all the channel's tritium enters the tank, so everything leaves through the roof outlet
    expect(rans.outletPerS + rans.permeationPerS).toBeCloseTo(rans.bredPerS, -10);
  });
  it("potential flow (the original path) still balances", () => {
    const p = run({ flowModel: "potential" });
    expect(p.layout).toBe("distributed");
    expect(p.flowInfo).toBeNull();
    expect(Math.abs(p.balance)).toBeLessThan(1e-8);
    expect(() => run({ flowModel: "potential", layout: "series" })).toThrow(/distributed/);
  });
  it("well-mixed limit: with D -> infinity every bred atom stays V / Q", () => {
    const mixed = run({ Sct: 1e-9 });
    let lo = Infinity, hi = 0;
    for (const c of mixed.c) if (Number.isFinite(c)) { lo = Math.min(lo, c); hi = Math.max(hi, c); }
    expect(hi / lo - 1).toBeLessThan(1e-3);
    // what permeates out does not reach the outlet: stay = (1 - permeated fraction) V / Q
    expect(mixed.meanStayS / (mixed.turnoverS * (1 - mixed.permeationPerS / mixed.bredPerS)) - 1).toBeLessThan(2e-3);
    expect(mixed.meanStayS / (mixed.turnoverS * (1 - mixed.permeationPerS / mixed.bredPerS)) - 1).toBeGreaterThan(-2e-3);
    // and the recirculating tank holds less than the stirred one but more than no residence at all
    expect(rans.meanStayS).toBeLessThan(mixed.meanStayS);
    expect(rans.meanStayS).toBeGreaterThan(0.3 * mixed.meanStayS);
  });
  it("peels gaps the flow cannot resolve and says so", () => {
    expect(rans.unresolvedM3).toBe(0);
    expect(rans.warnings).toEqual([]);
    expect(rans.stagnantFraction).toBeLessThan(0.01);
  });
  it("channel tritium straight to the outlet leaves less in the salt", () => {
    const out = run({ channelTritium: "outlet" });
    expect(Math.abs(out.balance)).toBeLessThan(1e-9);
    expect(out.inventoryMg).toBeLessThan(rans.inventoryMg);
    expect(Math.abs(out.outletPerS / rans.outletPerS - 1)).toBeLessThan(0.01); // permeation differs a little
  });
  it("caches the flow per tank and scales it to a new flow rate", () => {
    const again = run({});
    expect(again.flowInfo!.cached).toBe(true);
    expect(again.inventoryMg).toBe(rans.inventoryMg);
    const fast = run({ flow: 2.16 });
    expect(fast.flowInfo!.cached).toBe(false);
    expect(fast.flowInfo!.iterations).toBeLessThan(rans.flowInfo!.iterations);
    // high-Re similarity: twice the flow, half the residence
    expect(fast.inventoryMg * 2 / rans.inventoryMg).toBeGreaterThan(0.9);
    expect(fast.inventoryMg * 2 / rans.inventoryMg).toBeLessThan(1.1);
  });
});
