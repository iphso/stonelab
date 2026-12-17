// The reference implementation's outputs on the example tokamak (fixtures/lengyel_reference.json, written by
// make_lengyel_reference.py: CFS's extended-lengyel on cfspopcon) and the port inputs that rebuild its points.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { impurityCurve } from "../../src/atomic";
import { exampleTokamak, type LengyelInput } from "../../src/plasma";

const fx = (f: string) => JSON.parse(readFileSync(fileURLToPath(new URL(`./fixtures/${f}`, import.meta.url)), "utf8"));
const atomic = fx("radas_ar_ne.json");
export const curves = { argon: impurityCurve(atomic.argon, 1e20), neon: impurityCurve(atomic.neon, 1e20) };

type Species = { species: keyof typeof curves; weight: number };
export interface ReferenceCase {
  seed: Species[];
  fixed: Species[];
  /** Overrides of exampleTokamak, one value per point. */
  inputs: Record<string, number[]>;
  /** cfspopcon dataset names (as LengyelResult), one value per point; null where the reference masks (c_z <= 0). */
  outputs: Record<string, (number | null)[]>;
}
export const reference: {
  meta: { base: Record<string, number>; connection_length_at_10MA_m: [number, number]; versions: Record<string, string> };
  cases: Record<string, ReferenceCase>;
} = fx("lengyel_reference.json");

const mix = (s: Species[]) => (s.length ? { curves: s.map((x) => curves[x.species]), weights: s.map((x) => x.weight) } : undefined);

/** A case's points as port inputs: exampleTokamak with the scanned overrides. */
export function referencePoints(c: ReferenceCase): LengyelInput[] {
  return c.outputs.impurity_fraction.map((_, i) => {
    const over = Object.fromEntries(Object.entries(c.inputs).map(([k, v]) => [k, v[i]]));
    return exampleTokamak({ ...over, seed: mix(c.seed)!, fixed: mix(c.fixed) });
  });
}
