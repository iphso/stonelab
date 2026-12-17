import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { impurityCurve } from "../../../src/atomic";
import {
  exampleTokamak, extendedLengyel, LengyelBatch, lengyelRow, LENGYEL_IN_STRIDE, LENGYEL_OUT_STRIDE, type LengyelInput,
} from "../../../src/plasma";
import { reference, referencePoints } from "../lengyel-reference";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});
const atomic = JSON.parse(readFileSync(fileURLToPath(new URL("../fixtures/radas_ar_ne.json", import.meta.url)), "utf8"));
const ar = impurityCurve(atomic.argon, 1e20), ne = impurityCurve(atomic.neon, 1e20);

/** Random operating points around the example tokamak, wide enough to cross detachment-access limits. */
function scan(seed: LengyelInput["seed"], fixed: LengyelInput["fixed"], n: number): LengyelInput[] {
  let s = 12345;
  const rnd = () => ((s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
  return Array.from({ length: n }, () => {
    const Ip = (8 + 4 * rnd()) * 1e6;
    return exampleTokamak({
      seed, fixed, plasmaCurrent: Ip,
      powerCrossingSeparatrix: (60 + 140 * rnd()) * 1e6,
      separatrixElectronDensity: (0.6 + 1.0 * rnd()) * 1e20,
      divertorBroadeningFactor: 1.5 + 6 * rnd(),
      momentumLossFraction: 0.3 + 0.4 * rnd(),
      magneticFieldOnAxis: 10 + 2 * rnd(),
    });
  });
}

async function compare(inputs: LengyelInput[]) {
  const batch = new LengyelBatch(device, inputs[0]);
  const rows = new Float32Array(inputs.length * LENGYEL_IN_STRIDE);
  inputs.forEach((p, i) => rows.set(lengyelRow(p), i * LENGYEL_IN_STRIDE));
  const out = await batch.run(rows);
  batch.destroy();
  const worst = { c_z: 0, p_div: 0, alpha_t: 0, T_sep: 0, lambda_q: 0, f_rad: 0 };
  let nan = 0;
  inputs.forEach((p, i) => {
    const r = extendedLengyel(p);
    const o = (k: number) => out[i * LENGYEL_OUT_STRIDE + k];
    if (Number.isNaN(r.impurity_fraction)) { expect(o(0)).toBeNaN(); nan++; return; }
    const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);
    worst.c_z = Math.max(worst.c_z, rel(o(0), r.impurity_fraction));
    worst.f_rad = Math.max(worst.f_rad, Math.abs(o(1) - r.SOL_radiated_power_fraction));
    worst.lambda_q = Math.max(worst.lambda_q, rel(o(2) * 1e-3, r.lambda_q));
    worst.p_div = Math.max(worst.p_div, rel(o(3), r.neutral_pressure_in_divertor));
    worst.T_sep = Math.max(worst.T_sep, rel(o(4), r.separatrix_electron_temp));
    worst.alpha_t = Math.max(worst.alpha_t, rel(o(5), r.alpha_t));
  });
  return { worst, nan };
}

describe("LengyelBatch (WGSL, f32) vs extendedLengyel (f64)", () => {
  it("example nominal point and two lower-current, higher-density points", async () => {
    const seed = { curves: [ar], weights: [1] };
    const pts = [exampleTokamak({ seed }), exampleTokamak({ seed, plasmaCurrent: 9e6, separatrixElectronDensity: 1.1e20 }), exampleTokamak({ seed, plasmaCurrent: 8e6, separatrixElectronDensity: 1.4e20 })];
    const { worst } = await compare(pts);
    console.log("nominal", worst);
    expect(worst.c_z).toBeLessThan(1e-4);
    expect(worst.p_div).toBeLessThan(1e-4);
    expect(worst.alpha_t).toBeLessThan(1e-4);
  });
  it("4096 random operating points, argon seed + neon background", async () => {
    const pts = scan({ curves: [ar], weights: [1] }, { curves: [ne], weights: [0.002] }, 4096);
    const { worst, nan } = await compare(pts);
    console.log("random", worst, "unreachable (c_z <= 0):", nan);
    expect(worst.c_z).toBeLessThan(5e-4);
    expect(worst.p_div).toBeLessThan(5e-4);
    expect(worst.alpha_t).toBeLessThan(5e-4);
    expect(worst.T_sep).toBeLessThan(1e-5);
  });
  it("matches the reference implementation's outputs on the example tokamak (fixtures/lengyel_reference.json)", async () => {
    const worst = { c_z: 0, p_div: 0, alpha_t: 0, T_sep: 0 };
    for (const [name, c] of Object.entries(reference.cases)) {
      const inputs = referencePoints(c);
      const batch = new LengyelBatch(device, inputs[0]);
      const rows = new Float32Array(inputs.length * LENGYEL_IN_STRIDE);
      inputs.forEach((p, i) => rows.set(lengyelRow(p), i * LENGYEL_IN_STRIDE));
      const out = await batch.run(rows);
      batch.destroy();
      const ref = c.outputs;
      inputs.forEach((_, i) => {
        const o = (k: number) => out[i * LENGYEL_OUT_STRIDE + k];
        if (ref.impurity_fraction[i] === null) { expect(o(0), `${name}[${i}]`).toBeNaN(); return; }
        // c_z near zero (edge of detachment access) is a difference of nearly equal terms: floor its scale at 1e-3.
        worst.c_z = Math.max(worst.c_z, Math.abs(o(0) - ref.impurity_fraction[i]!) / Math.max(ref.impurity_fraction[i]!, 1e-3));
        worst.p_div = Math.max(worst.p_div, Math.abs(o(3) / ref.neutral_pressure_in_divertor[i]! - 1));
        worst.T_sep = Math.max(worst.T_sep, Math.abs(o(4) / ref.separatrix_electron_temp[i]! - 1));
        worst.alpha_t = Math.max(worst.alpha_t, Math.abs(o(5) / ref.alpha_t[i]! - 1));
      });
    }
    console.log("reference", worst);
    expect(worst.c_z).toBeLessThan(5e-4);
    expect(worst.p_div).toBeLessThan(5e-4);
    expect(worst.alpha_t).toBeLessThan(5e-4);
    expect(worst.T_sep).toBeLessThan(1e-5);
  });
});
