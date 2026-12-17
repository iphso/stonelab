// The live solver's scheme on the validation suite's case with no closed form: the alumina block
// in a corner of the 100 x 60 x 80 mm cavity (src/stonelab/em/validation.py, cavity_loaded_block).
// Palace, Meep and openEMS agree on its resonances (docs/em.md); the Yee scheme at 2.5 mm, run on
// the CPU here and rung by a broadband pulse, must find the same four.
import { describe, expect, it } from "vitest";
import { frequencyGrid, peaks, spectrum } from "../../src/em/spectrum.js";
import { EPS0, MU0, nodeIndex, stableDt, yeeCoefficients, yeeState, yeeStepReference } from "../../src/em/yee.js";

// Palace at 6 mm elements, order 4 (converged; the FDTD runs extrapolate to the same values)
const PALACE = [1.56993e9, 1.67589e9, 2.24302e9, 2.36284e9];

describe("the loaded block", () => {
  it("rings at Palace's four resonances", () => {
    const dx = 2.5e-3;
    const dims = [40, 24, 32] as const;
    const [nx, ny, nz] = dims;
    const permittivity = new Float32Array(nx * ny * nz).fill(1);
    const conductivity = new Float32Array(nx * ny * nz);
    // alumina, eps_r 9.8, tan(delta) 2e-4 at 2.25 GHz as a conductivity (validation.py's ALUMINA)
    const sigma = 2 * Math.PI * 2.25e9 * EPS0 * 9.8 * 2e-4;
    for (let k = 0; k < 12; k++) for (let j = 0; j < 12; j++) for (let i = 0; i < 16; i++) {
      permittivity[i + nx * (j + ny * k)] = 9.8;
      conductivity[i + nx * (j + ny * k)] = sigma;
    }
    const dt = stableDt(dx);
    const coefficients = yeeCoefficients(dims, dx, dt, { permittivity, conductivity });
    const state = yeeState(dims);
    // a broadband pulse into all three components at a point off every symmetry plane, heard at another
    const source = nodeIndex(dims, 27, 9, 21);
    const probe = nodeIndex(dims, 13, 17, 9);
    const centre = 1.9e9;
    const width = 0.35 / (centre * dt);
    const steps = 14_000;
    const record = new Float64Array(steps);
    for (let n = 0; n < steps; n++) {
      yeeStepReference(state, coefficients, dt / (MU0 * dx));
      const x = (n - 4 * width) / width;
      const drive = Math.exp(-x * x) * Math.sin(2 * Math.PI * centre * n * dt);
      for (let c = 0; c < 3; c++) state.e[source * 4 + c] = state.e[source * 4 + c]! + drive;
      record[n] = state.e[probe * 4]! + state.e[probe * 4 + 1]! + state.e[probe * 4 + 2]!;
    }
    // skip the pulse itself: the record after it is the cavity ringing
    const ringing = record.subarray(Math.round(8 * width));
    const freqs = frequencyGrid(1.4e9, 2.5e9, 2201);
    const recordLength = ringing.length * dt;
    const found = peaks(freqs, spectrum(ringing, dt, freqs), { count: 12, minRelative: 0.005, minSeparation: 2.5 / recordLength });
    // every Palace resonance has a line here. 5e-3: the Yee scheme at 2.5 mm sits below the
    // converged frequencies by up to ~0.3% where the field is in the alumina (modes 3 and 4; the
    // 2 mm runs were 0.1-0.14% low, and the error goes as dx^2), and the ~16 MHz record is
    // refined by a parabola. (Above them, near 2.45 GHz, is a fifth mode Palace's four-mode
    // search did not reach.)
    for (const f of PALACE) {
      const nearest = found.reduce((a, b) => (Math.abs(b.frequency - f) < Math.abs(a.frequency - f) ? b : a));
      expect(Math.abs(nearest.frequency - f) / f).toBeLessThan(5e-3);
    }
    // modes 1 and 2 live mostly in the air, where the scheme's dispersion barely acts
    const close = (f: number) => found.reduce((a, b) => (Math.abs(b.frequency - f) < Math.abs(a.frequency - f) ? b : a)).frequency;
    expect(Math.abs(close(PALACE[0]!) - PALACE[0]!) / PALACE[0]!).toBeLessThan(5e-4);
    expect(Math.abs(close(PALACE[1]!) - PALACE[1]!) / PALACE[1]!).toBeLessThan(5e-4);
  });
});
