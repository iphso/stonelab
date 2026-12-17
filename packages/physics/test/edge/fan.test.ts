import { describe, expect, it } from "vitest";
import { fanProblems, type SolTube } from "../../src/edge/sol";

// Only depth and strike matter to fanProblems.
const fan = (strikes: [number, number][]) => strikes.map(([R, Z], i) => ({ depth: (i + 1) * 1e-3, strike: { R, Z } }) as unknown as SolTube);

describe("fanProblems (one structured divertor leg)", () => {
  it("accepts strikes marching along one target, including a corner step a few times the median", () => {
    expect(fanProblems(fan([[1.737, -1.504], [1.739, -1.507], [1.742, -1.509], [1.744, -1.513], [1.76, -1.53], [1.765, -1.536]]))).toEqual([]);
  });
  it("flags a tube that ends on another surface (SPARC's 4.8 mm tube on the baffle nose)", () => {
    const p = fanProblems(fan([[1.737, -1.504], [1.739, -1.507], [1.742, -1.509], [1.744, -1.513], [1.767, -1.539], [1.775, -1.549], [1.646, -1.179]]));
    expect(p).toHaveLength(1);
    expect(p[0]).toMatch(/^tube 6 \(7\.00 mm\)/);
  });
});
