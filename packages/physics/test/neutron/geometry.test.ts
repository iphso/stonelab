// BlanketGeometry vs OpenMC's own cell lookup on the identical model (OpenMC geometry exports that carry their own
// parameters): $STONELAB_DATA/blanket/geom_points.json (an earlier build) and blanket/example/geom_points.json (the
// example blanket, validation/neutron_example/run.py points). Each is skipped when its file isn't present.
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { BlanketGeometry, OUTSIDE, REGIONS } from "../../src/neutron/index.js";
import { dataPath } from "../data";
import { damageVolumes } from "../../src/neutron/index.js";

const PATHS = [process.env.BLANKET_GEOM_POINTS ?? dataPath("blanket/geom_points.json"), dataPath("blanket/example/geom_points.json")];

for (const PATH of PATHS) {
  describe.skipIf(!existsSync(PATH))(`neutron geometry vs OpenMC (${PATH.split("/").slice(-2).join("/")})`, () => {
    it("assigns every sampled point to the same cell", () => {
      const d = JSON.parse(readFileSync(PATH, "utf8")) as { params: Record<string, number>; R: number[]; Z: number[]; cell: string[] };
      const geom = new BlanketGeometry(d.params);
      const bad: string[] = [];
      for (let i = 0; i < d.R.length; i++) {
        const r = geom.region(d.R[i], d.Z[i]);
        // OpenMC's "void" cell is everything outside the coil box: the bore or beyond ("outside": past its vacuum sphere)
        const ours = r === OUTSIDE || REGIONS[r] === "bore" ? "void" : REGIONS[r];
        const theirs = d.cell[i] === "outside" ? "void" : d.cell[i];
        if (ours !== theirs) bad.push(`(${d.R[i].toFixed(2)}, ${d.Z[i].toFixed(2)}): ours ${ours}, openmc ${d.cell[i]}, d=${geom.distance(d.R[i], d.Z[i]).toFixed(4)}`);
      }
      expect(bad.slice(0, 10)).toEqual([]);
    });
  });
}

describe("layer volumes (closed form)", () => {
  it("a circular build's VV layers are Pappus annuli: 2 pi R0 x pi ((a + t1)^2 - (a + t0)^2)", () => {
    const R0 = 450, a = 120;
    const geom = new BlanketGeometry({ R0, a, kappa: 1, delta: 0 });
    const vol = damageVolumes(geom);
    const names = ["fw", "vv_in", "channel", "be", "vv_out"];
    let inner = 0;
    geom.layerEdges.forEach((e, k) => {
      const exact = 2 * Math.PI * R0 * Math.PI * ((a + e) ** 2 - (a + inner) ** 2);
      // the 96-gon and its offsets sit within ~1e-3 of the circles in area
      expect(Math.abs(vol[names[k]!]! / exact - 1)).toBeLessThan(2e-3);
      inner = e;
    });
  });
});
