import { describe, expect, it } from "vitest";
import { thermalWaveAnalytical, thermalWavePenetrationDepth } from "../../src/heat/reference.js";

const PARAMS = { ambientTemperature: 20.0, amplitude: 15.0, alpha: 1.0, period: 104.0 };

// Cross-language check: these values were computed by StoneLab's own Python
// reference (stonelab.reference.thermal_wave_analytical), not derived from this
// TS port -- this test fails if the two formulas ever diverge, not just if this
// file's own math is internally inconsistent.
const PYTHON_CASES: { depth: number; t: number; value: number }[] = [
  { depth: 0, t: 0.0, value: 35.0 },
  { depth: 0, t: 13.0, value: 30.606601717798213 },
  { depth: 0, t: 52.0, value: 5.0 },
  { depth: 0, t: 97.3, value: 33.7878233011169 },
  { depth: 2, t: 0.0, value: 29.961929643057694 },
  { depth: 2, t: 13.0, value: 29.596375057551462 },
  { depth: 2, t: 52.0, value: 10.038070356942306 },
  { depth: 2, t: 97.3, value: 27.735442178110905 },
  { depth: 5, t: 0.0, value: 24.060975853553032 },
  { depth: 5, t: 13.0, value: 26.268474773781996 },
  { depth: 5, t: 52.0, value: 15.939024146446968 },
  { depth: 5, t: 97.3, value: 21.840902501123924 },
  { depth: 10, t: 0.0, value: 19.560882773266197 },
  { depth: 10, t: 13.0, value: 21.52881131363529 },
  { depth: 10, t: 52.0, value: 20.439117226733803 },
  { depth: 10, t: 97.3, value: 18.57197464490943 },
];

describe("thermalWaveAnalytical", () => {
  it("matches stonelab.reference.thermal_wave_analytical (Python) at every sampled (depth, t)", () => {
    for (const { depth, t, value } of PYTHON_CASES) {
      expect(thermalWaveAnalytical(depth, t, PARAMS)).toBeCloseTo(value, 9);
    }
  });

  it("matches the driven face's exact boundary condition at depth 0", () => {
    // T(0, t) = ambient + amplitude * cos(omega * t), no decay/phase-lag at the
    // driven face itself.
    const omega = (2 * Math.PI) / PARAMS.period;
    for (const t of [0, 10, 55.5, 200]) {
      const expected = PARAMS.ambientTemperature + PARAMS.amplitude * Math.cos(omega * t);
      expect(thermalWaveAnalytical(0, t, PARAMS)).toBeCloseTo(expected, 9);
    }
  });
});

describe("thermalWavePenetrationDepth", () => {
  it("matches stonelab.reference.thermal_wave_penetration_depth (Python)", () => {
    expect(thermalWavePenetrationDepth(1.0, 104.0)).toBeCloseTo(5.753627391751592, 9);
  });
});
