import { describe, expect, it } from "vitest";
import { exampleTokamak, extendedLengyel, type LengyelInput, type LengyelResult } from "../../src/plasma";
import { curves, reference, referencePoints } from "./lengyel-reference";

// The extended Lengyel model on the example tokamak (presets.ts): point-for-point against the reference
// implementation (CFS's extended-lengyel on cfspopcon; make_lengyel_reference.py writes the fixture), then the
// trends any operating point must show.
const seed = { curves: [curves.argon], weights: [1] };
/** c_z and the radiated fraction above the X-point go to zero at the edge of detachment access as differences of
 * nearly equal terms, so near zero their error is absolute (~1e-12, set by the ~1e-9 agreement of q_parallel):
 * below 1e-3 they are compared to 1e-8 of 1e-3. */
const FLOOR: Record<string, number> = { impurity_fraction: 1e-3, radiated_fraction_above_xpt: 1e-3 };

describe("extended Lengyel vs the reference implementation on the example tokamak", () => {
  it("rebuilds the reference's inputs from exampleTokamak", () => {
    const p = exampleTokamak({ seed });
    for (const [k, v] of Object.entries(reference.meta.base)) expect(p[k as keyof LengyelInput], k).toBeCloseTo(v, 12);
    const [L, Lx] = reference.meta.connection_length_at_10MA_m;
    expect(p.parallelConnectionLength).toBe(L);
    expect(p.parallelConnectionLengthOmpToXpt).toBe(Lx);
  });
  for (const [name, c] of Object.entries(reference.cases)) {
    it(`matches every output to 1e-8 on ${name}`, () => {
      let worst = 0, worstKey = "";
      referencePoints(c).forEach((p, i) => {
        const r = extendedLengyel(p);
        const masked = c.outputs.impurity_fraction[i] === null;
        for (const [k, vals] of Object.entries(c.outputs)) {
          const want = vals[i], got = r[k as keyof LengyelResult];
          // Past detachment access (c_z <= 0) the reference masks c_z and everything downstream turns NaN, but its
          // separatrix Z_eff reads 1: xarray's sum skips the NaN impurity terms. The port keeps that one NaN too.
          if (masked && k === "separatrix_z_effective") { expect(got, `${k}[${i}]`).toBeNaN(); continue; }
          if (want === null) { expect(got, `${k}[${i}]`).toBeNaN(); continue; }
          const e = Math.abs(got - want) / Math.max(Math.abs(want), FLOOR[k] ?? 1e-300);
          if (Number.isNaN(e) || e > worst) { worst = Number.isNaN(e) ? Infinity : e; worstKey = `${k}[${i}]`; }
        }
      });
      expect(worst, worstKey).toBeLessThan(1e-8);
    });
  }
});

describe("extended Lengyel on the example tokamak", () => {
  const nominal = extendedLengyel(exampleTokamak({ seed }));
  it("needs a finite, small argon fraction to detach at the nominal point", () => {
    expect(nominal.impurity_fraction).toBeGreaterThan(0);
    expect(nominal.impurity_fraction).toBeLessThan(0.1);
    expect(nominal.neutral_pressure_in_divertor).toBeGreaterThan(0);
  });
  it("needs more seeding for more power and less for a denser separatrix", () => {
    const hotter = extendedLengyel(exampleTokamak({ seed, powerCrossingSeparatrix: 130e6 }));
    const denser = extendedLengyel(exampleTokamak({ seed, separatrixElectronDensity: 1.3e20 }));
    expect(hotter.impurity_fraction).toBeGreaterThan(nominal.impurity_fraction);
    expect(denser.impurity_fraction).toBeLessThan(nominal.impurity_fraction);
  });
});
