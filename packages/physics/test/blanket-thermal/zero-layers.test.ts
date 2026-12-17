// Zero- and near-zero-thickness vessel layers (e.g. the library's "No Be multiplier"): an
// absent layer drops out (no singular columns), a whole band may vanish, and a 1e-4 cm
// layer gives results continuous with the zero case, in the 1-D model and the 2-D field.
import { describe, expect, it } from "vitest";
import { evaluate, evaluate2D, withDesign, type LayerThicknesses } from "../../src/blanket-thermal/index.js";
import { solveSlab, type SlabLayer } from "../../src/thermal/slab.js";
import { constantConductivity } from "../../src/thermal/materials.js";

const THIN = 1e-6; // 1e-4 cm
const cases: [string, Partial<LayerThicknesses>, Partial<LayerThicknesses>][] = [
  ["be = 0", { be: 0 }, { be: THIN }],
  ["fw (W) = 0", { fw: 0 }, { fw: THIN }],
  ["inner VV = 0", { vv_in: 0 }, { vv_in: THIN }],
  ["outer band gone (be = vv_out = 0)", { be: 0, vv_out: 0 }, { be: THIN, vv_out: THIN }],
  ["inner band gone (fw = vv_in = 0)", { fw: 0, vv_in: 0 }, { fw: THIN, vv_in: THIN }],
];
const close = (a: number, b: number, tol: number) => (Number.isNaN(a) ? true : Math.abs(a - b) < tol);

describe("generic slab: absent layers", () => {
  it("a zero-thickness layer is a surface source, the limit of a thin one", () => {
    const mk = (t: number): SlabLayer[] => [
      { thickness: 0.01, material: constantConductivity(20), generation: 1e5, decayLength: Infinity },
      { thickness: t, material: constantConductivity(15), generation: 3e5, decayLength: 0.1, contactToNext: 1e4 },
      { thickness: 0.02, material: constantConductivity(50), generation: 2e5, decayLength: Infinity },
    ];
    const bc = [{ kind: "flux", q: 2e5 }, { kind: "convective", h: 4000, T: 820 }] as const;
    const z = solveSlab(mk(0), bc[0], bc[1]), t = solveSlab(mk(1e-9), bc[0], bc[1]);
    expect(Number.isFinite(z.tStart[0])).toBe(true);
    // the thin layer still has its contact resistance (flux 6e5 W/m^2 through 1e4 W/m^2K); the absent one has no interface
    expect(Math.abs(t.tStart[0] - z.tStart[0] - 6e5 / 1e4)).toBeLessThan(1e-3);
    const noContact = (L: SlabLayer[]) => L.map((l) => ({ ...l, contactToNext: undefined }));
    expect(Math.abs(solveSlab(noContact(mk(0)), bc[0], bc[1]).tStart[0] - solveSlab(noContact(mk(1e-9)), bc[0], bc[1]).tStart[0])).toBeLessThan(1e-4);
  });
});

for (const mode of ["density", "total"] as const) {
  describe(`zero-thickness layers (heating mode ${mode})`, () => {
    for (const [name, zero, thin] of cases) {
      it(`${name}: 1-D and 2-D solve, close energy, and match the 1e-4 cm layer`, () => {
        const dz = withDesign({ layers: zero, heating: { mode } }), dt = withDesign({ layers: thin, heating: { mode } });
        const a = evaluate(dz), b = evaluate(dt);
        expect(Math.abs(a.energy.relResidual)).toBeLessThan(1e-12);
        for (const k of ["wK", "inconelK", "beK", "vvOutK"] as const) expect(close(a.peaks[k], b.peaks[k], 0.05)).toBe(true);
        expect(Math.abs(a.coolant.outletK - b.coolant.outletK)).toBeLessThan(5e-3); // density mode: the thin layer's own ~kW
        for (const l of Object.keys(zero) as (keyof LayerThicknesses)[]) {
          const key = ({ fw: "wK", vv_in: "inconelK", be: "beK", vv_out: "vvOutK" } as const)[l as "fw"];
          expect(Number.isNaN(a.peaks[key])).toBe(true); // absent layer: no peak
        }
        const A = evaluate2D(dz, { exportGrid: null }), Bt = evaluate2D(dt, { exportGrid: null });
        expect(A.warnings.filter((w) => w.includes("2-D") || w.includes("coupling"))).toEqual([]);
        expect(Math.abs(A.energy.relResidual)).toBeLessThan(1e-10);
        for (const k of ["w", "inconelInner", "be", "inconelOuter"] as const) expect(close(A.peaks[k].K, Bt.peaks[k].K, 0.1)).toBe(true);
        expect(Math.abs(A.coolant.outletK - Bt.coolant.outletK)).toBeLessThan(0.02);
      });
    }
  });
}

it("the field export skips absent layers", () => {
  const r = evaluate2D(withDesign({ layers: { be: 0 } }));
  const regions = new Set(r.field!.region);
  expect(regions.has(4)).toBe(false);
  expect(regions.has(5)).toBe(true);
});

it("a zero-thickness channel is refused clearly", () => {
  expect(() => evaluate(withDesign({ layers: { channel: 0 } }))).toThrow(/channel/);
});
