import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates, impurityCooling } from "../../src/atomic";
import { CoupledTubes, bandEdges, buildSolTubes, legForTube, scenarioTubes } from "../../src/edge";
import { Equilibrium } from "../../src/magnetics";
import { EXAMPLE_SOL, exampleGeqdsk } from "./example-machine";

const rd = (p: string) => readFileSync(fileURLToPath(new URL(p, import.meta.url)), "utf8");
const eq = Equilibrium.fromGeqdsk(exampleGeqdsk());

describe("cross-field coupling geometry", () => {
  const tubes = scenarioTubes(eq, EXAMPLE_SOL, -1), edges = buildSolTubes(eq, bandEdges(EXAMPLE_SOL.depthsMm), -1);
  const H = new HydrogenRates(JSON.parse(rd("../plasma/fixtures/rates_deuterium.json")));
  const ar = impurityCooling(JSON.parse(rd("../plasma/fixtures/radas_ar_ne.json")).argon);
  const legs = tubes.map((t) => legForTube(t, "traced", { Psep: 120e6, nsep: 1e20, cz: 0.006 }, H, ar, EXAMPLE_SOL, 40));
  const ct = new CoupledTubes(eq, tubes, edges, legs, { chiPerp: 1, dPerp: 0.3, segments: 40 });

  it("gives segment volumes consistent with each tube's 1-D area profile (flux conservation)", () => {
    for (const spread of ct.volumeConsistency()) expect(spread).toBeLessThan(1e-5);
  });
  it("sums the tubes' upstream areas to the band's flux area at the midplane", () => {
    const e = bandEdges(EXAMPLE_SOL.depthsMm), Rs = eq.midplaneR();
    const f = eq.field(Rs + 0.5 * (e[0] + e[e.length - 1]), eq.axis.Z);
    const expected = (2 * Math.PI * Rs * (e[e.length - 1] - e[0]) * f.Bp) / f.B;
    const sum = ct.upstreamArea.reduce((a, b) => a + b, 0);
    expect(Math.abs(sum / expected - 1)).toBeLessThan(5e-3);
  });
  it("uses the same interface conductance from both sides", () => {
    ct.segs.forEach((segs, i) => segs.forEach((sg, k) => {
      for (const nb of sg.nb) {
        const back = ct.segs[nb.j][nb.k].nb.find((x) => x.j === i)!;
        expect(back.areaOverDr).toBe(nb.areaOverDr);
        expect(nb.k).toBe(k);
      }
    }));
  });
});
