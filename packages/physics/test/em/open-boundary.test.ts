// Open boundaries on the CPU reference: a plane wave (a current sheet in a box periodic in x and
// y, absorbing in z) through a dielectric slab, against the Airy closed form for its
// transmission, and the absorbing face's own reflection.
import { describe, expect, it } from "vitest";
import { frequencyGrid, spectrum } from "../../src/em/spectrum.js";
import { C0, MU0, murFactor, nodeIndex, stableDt, slabTransmission, yeeCoefficients, yeeState, yeeStepReference, type YeeBoundary } from "../../src/em/yee.js";

const DX = 1e-3;
const DIMS = [2, 2, 500] as const;
const BOUNDARY: YeeBoundary = { x: "periodic", y: "periodic", z: "absorbing" };
const SOURCE_K = 60;
const SLAB = { from: 220, to: 240, permittivity: 4 }; // 20 mm of eps_r 4 (n = 2)
const PROBE_K = 380;

/** E.x at the probe over `steps` steps, from a broadband pulse sheet; with or without the slab. */
function run(withSlab: boolean, steps: number, probeK = PROBE_K): Float64Array {
  const [nx, ny, nz] = DIMS;
  const permittivity = new Float32Array(nx * ny * nz).fill(1);
  if (withSlab) {
    for (let k = SLAB.from; k < SLAB.to; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) permittivity[i + nx * (j + ny * k)] = SLAB.permittivity;
  }
  const dt = stableDt(DX);
  const coefficients = yeeCoefficients(DIMS, DX, dt, { permittivity, conductivity: 0 }, BOUNDARY);
  const mur: [number, number] = [murFactor(DX, dt, 1), murFactor(DX, dt, 1)];
  const state = yeeState(DIMS);
  const width = 0.06e-9 / dt;
  const record = new Float64Array(steps);
  const probe = nodeIndex(DIMS, 0, 0, probeK) * 4;
  for (let n = 0; n < steps; n++) {
    const x = (n - 4 * width) / width;
    yeeStepReference(state, coefficients, dt / (MU0 * DX), { plane: SOURCE_K, component: 0, value: Math.exp(-x * x) * Math.sin(2 * Math.PI * 5e9 * n * dt) }, BOUNDARY, mur);
    record[n] = state.e[probe]!;
  }
  return record;
}

describe("open boundaries", () => {
  it("transmit a plane wave through a slab as the Airy formula says", () => {
    const dt = stableDt(DX);
    const steps = 4000;
    const free = run(false, steps);
    const slab = run(true, steps);
    const freqs = frequencyGrid(2e9, 8e9, 121);
    // the whole transient is in the record (the absorbing faces take it away): no window
    const sFree = spectrum(free, dt, freqs, "none");
    const sSlab = spectrum(slab, dt, freqs, "none");
    let worst = 0;
    let spread = 0;
    freqs.forEach((f, i) => {
      const { t } = slabTransmission(SLAB.permittivity, (SLAB.to - SLAB.from) * DX, f);
      worst = Math.max(worst, Math.abs(sSlab[i]! / sFree[i]! - t));
      spread = Math.max(spread, 1 - t);
    });
    // the fringes are real (|T| dips to 0.8 for n = 2), and the scheme follows them closely: the
    // residue is the Yee scheme's phase error inside the slab plus what the absorbing faces return
    expect(spread).toBeGreaterThan(0.15);
    expect(worst).toBeLessThan(1e-2); // measured 5.8e-3 over 2-8 GHz
  });

  it("absorb a wave arriving at the z faces", () => {
    // the pulse heading for z = nz passes a probe 40 cells from the face; what comes back is the
    // face's reflection, separated in time from the outgoing pulse
    const dt = stableDt(DX);
    const steps = 2400;
    const record = run(false, steps, 460);
    const cells = (k: number) => k / (0.99 / Math.sqrt(3)); // steps to cross k cells at the Courant speed
    const outgoing = record.subarray(0, Math.round(cells(460 - SOURCE_K) + 600));
    const returning = record.subarray(Math.round(cells(460 - SOURCE_K + 80) + 300));
    const peak = (r: Float64Array) => r.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    expect(peak(returning) / peak(outgoing)).toBeLessThan(0.02);
    expect(dt).toBeGreaterThan(0);
  });

  it("has an Airy formula that conserves energy without loss and absorbs with it", () => {
    for (const f of [1e9, 3.3e9, 7.7e9]) {
      const { t, r } = slabTransmission(4, 0.02, f);
      expect(t * t + r * r).toBeCloseTo(1, 12);
      const lossy = slabTransmission(4, 0.02, f, 0.5);
      expect(lossy.t * lossy.t + lossy.r * lossy.r).toBeLessThan(1);
    }
    // a half-wave slab is transparent: n d = lambda0 / 2
    const halfWave = C0 / (2e9 * 2 * 2);
    expect(slabTransmission(4, halfWave, 2e9).t).toBeCloseTo(1, 12);
    // a quarter-wave one reflects most: |r| = (n^2 - 1) / (n^2 + 1)
    expect(slabTransmission(4, halfWave / 2, 2e9).r).toBeCloseTo(3 / 5, 12); // n = 2
  });
});
