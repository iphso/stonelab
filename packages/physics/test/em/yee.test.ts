// The Yee scheme FdtdSolver runs, on the CPU (yeeStepReference, f64), against closed forms:
// a discrete cavity eigenmode's exact time evolution, conductive decay, a driven resonance, and
// convergence of the discrete TE101 frequency to the continuum one. test/em/gpu checks the
// WGSL against this reference.
import { describe, expect, it } from "vitest";
import {
  C0,
  EPS0,
  cavityFrequency,
  nodeIndex,
  stableDt,
  yeeCavityFrequency,
  yeeCoefficients,
  yeeState,
  yeeStepReference,
  MU0,
} from "../../src/em/yee.js";

const DIMS = [10, 6, 8] as const;
const DX = 0.01;
const EPS_R = 2.1;
const DT = stableDt(DX);
const H_COEFFICIENT = DT / (MU0 * DX);

/** TE101's E.y shape on the grid: sin(pi i / nx) sin(pi k / nz) on every live E.y edge. */
function te101(state: ReturnType<typeof yeeState>): Float64Array {
  const [nx, ny, nz] = DIMS;
  const shape = new Float64Array(state.e.length);
  for (let k = 1; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 1; i < nx; i++) {
    shape[nodeIndex(DIMS, i, j, k) * 4 + 1] = Math.sin((Math.PI * i) / nx) * Math.sin((Math.PI * k) / nz);
  }
  return shape;
}

function project(e: Float64Array, shape: Float64Array): number {
  let num = 0;
  let den = 0;
  for (let n = 0; n < e.length; n++) {
    num += e[n]! * shape[n]!;
    den += shape[n]! * shape[n]!;
  }
  return num / den;
}

describe("Yee coefficients", () => {
  it("leave every wall edge and every edge of a PEC cell dead", () => {
    const [nx, ny, nz] = DIMS;
    const pec = new Uint8Array(nx * ny * nz);
    pec[3 + nx * (2 + ny * 4)] = 1;
    const c = yeeCoefficients(DIMS, DX, DT, { permittivity: 1, conductivity: 0, pec });
    const cb = (i: number, j: number, k: number, comp: number) => c[nodeIndex(DIMS, i, j, k) * 8 + 4 + comp]!;
    expect(cb(4, 0, 4, 0)).toBe(0); // E.x on the y = 0 wall
    expect(cb(4, 3, nz, 0)).toBe(0); // E.x on the z = nz wall
    expect(cb(0, 3, 4, 1)).toBe(0); // E.y on the x = 0 wall
    expect(cb(nx, 3, 4, 2)).toBe(0); // E.z on the x = nx wall
    expect(cb(nx, 3, 4, 0)).toBe(0); // E.x past the box
    expect(cb(4, 3, 4, 1)).toBeCloseTo(DT / (EPS0 * DX), 0);
    // the PEC cell (3, 2, 4)'s 12 edges
    for (const [i, j, k] of [[3, 2, 4], [3, 3, 4], [3, 2, 5], [3, 3, 5]]) expect(cb(i!, j!, k!, 0)).toBe(0);
    for (const [i, j, k] of [[3, 2, 4], [4, 2, 4], [3, 2, 5], [4, 2, 5]]) expect(cb(i!, j!, k!, 1)).toBe(0);
    for (const [i, j, k] of [[3, 2, 4], [4, 2, 4], [3, 3, 4], [4, 3, 4]]) expect(cb(i!, j!, k!, 2)).toBe(0);
    expect(cb(5, 2, 4, 1)).not.toBe(0);
  });

  it("average the cells sharing an edge", () => {
    const [nx, ny, nz] = DIMS;
    const eps = new Float32Array(nx * ny * nz).fill(1);
    eps[3 + nx * (2 + ny * 4)] = 9; // one of E.x(3, 3, 5)'s four cells: (3, 2..3, 4..5)
    const c = yeeCoefficients(DIMS, DX, DT, { permittivity: eps, conductivity: 0 });
    expect(c[nodeIndex(DIMS, 3, 3, 5) * 8 + 4]).toBeCloseTo(DT / (EPS0 * 3 * DX), 0);
  });
});

describe("the Yee scheme in a PEC cavity", () => {
  it("evolves a discrete TE101 mode exactly as cos(n theta + theta/2) / cos(theta/2)", () => {
    const coefficients = yeeCoefficients(DIMS, DX, DT, { permittivity: EPS_R, conductivity: 0 });
    const state = yeeState(DIMS);
    const shape = te101(state);
    state.e.set(shape);
    // theta from the coefficients as stored (f32), so the comparison is exact to f64 rounding
    const cb = coefficients[nodeIndex(DIMS, 5, 3, 4) * 8 + 5]!;
    const sum = Math.sin(Math.PI / (2 * DIMS[0])) ** 2 + Math.sin(Math.PI / (2 * DIMS[2])) ** 2;
    const theta = 2 * Math.asin(Math.sqrt(cb * H_COEFFICIENT * sum));
    let worst = 0;
    for (let n = 1; n <= 3000; n++) {
      yeeStepReference(state, coefficients, H_COEFFICIENT);
      const expected = Math.cos(n * theta + theta / 2) / Math.cos(theta / 2);
      worst = Math.max(worst, Math.abs(project(state.e, shape) - expected));
    }
    expect(worst).toBeLessThan(1e-9);
    // and nothing leaked into E.x or E.z
    let other = 0;
    for (let n = 0; n < state.e.length; n += 4) other = Math.max(other, Math.abs(state.e[n]!), Math.abs(state.e[n + 2]!));
    expect(other).toBeLessThan(1e-12);
    // theta is the discrete dispersion relation's (to the coefficients' f32 rounding)
    const f = yeeCavityFrequency(DIMS, DX, DT, EPS_R, [1, 0, 1]);
    expect(Math.abs(theta / (2 * Math.PI * DT) - f) / f).toBeLessThan(1e-7);
  });

  it("decays a mode by sqrt(ca) per step in a conductor, i.e. at Q = omega eps / sigma", () => {
    const f = cavityFrequency([0.1, 0.06, 0.08], EPS_R, [1, 0, 1]);
    const q = 200;
    const sigma = (2 * Math.PI * f * EPS0 * EPS_R) / q;
    const coefficients = yeeCoefficients(DIMS, DX, DT, { permittivity: EPS_R, conductivity: sigma });
    const state = yeeState(DIMS);
    const shape = te101(state);
    state.e.set(shape);
    const ca = coefficients[nodeIndex(DIMS, 5, 3, 4) * 8 + 1]!;
    const period = Math.round(1 / (f * DT));
    const envelope = (from: number) => {
      let peak = 0;
      for (let n = 0; n < period; n++) {
        yeeStepReference(state, coefficients, H_COEFFICIENT);
        peak = Math.max(peak, Math.abs(project(state.e, shape)));
      }
      return { peak, at: from + period / 2 };
    };
    const first = envelope(0);
    for (let n = 0; n < 20 * period; n++) yeeStepReference(state, coefficients, H_COEFFICIENT);
    const later = envelope(21 * period);
    const measured = later.peak / first.peak;
    expect(measured).toBeCloseTo(Math.sqrt(ca) ** (later.at - first.at), 2);
    // and sqrt(ca) per step is the continuum decay exp(-sigma t / (2 eps)) (to f32 rounding of ca)
    expect(Math.abs(Math.sqrt(ca) / Math.exp((-sigma * DT) / (2 * EPS0 * EPS_R)) - 1)).toBeLessThan(1e-7);
  });

  it("rings a driven pulse up at the discrete TE101 frequency", () => {
    const coefficients = yeeCoefficients(DIMS, DX, DT, { permittivity: EPS_R, conductivity: 0 });
    const state = yeeState(DIMS);
    const f0 = yeeCavityFrequency(DIMS, DX, DT, EPS_R, [1, 0, 1]);
    const source = nodeIndex(DIMS, 5, 3, 4);
    const probe = nodeIndex(DIMS, 3, 2, 3) * 4 + 1;
    const width = 1.5 / (f0 * DT);
    const trace: number[] = [];
    for (let n = 0; n < 8000; n++) {
      const x = (n - 3 * width) / width;
      yeeStepReference(state, coefficients, H_COEFFICIENT, { node: source, component: 1, value: Math.exp(-x * x) * Math.sin(2 * Math.PI * f0 * n * DT) });
      trace.push(state.e[probe]!);
    }
    // the spectrum's strongest line in 1-2.2 GHz, refined by a parabola through the top three bins
    const spectrum = (f: number) => {
      let re = 0;
      let im = 0;
      trace.forEach((v, n) => {
        const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (trace.length - 1));
        re += v * w * Math.cos(2 * Math.PI * f * n * DT);
        im -= v * w * Math.sin(2 * Math.PI * f * n * DT);
      });
      return Math.hypot(re, im);
    };
    const df = 1e6;
    let best = 0;
    let bestF = 0;
    for (let f = 1.0e9; f <= 2.2e9; f += df) {
      const s = spectrum(f);
      if (s > best) {
        best = s;
        bestF = f;
      }
    }
    const [a, b, c] = [spectrum(bestF - df), best, spectrum(bestF + df)];
    const peak = bestF + (df * (a - c)) / (2 * (a - 2 * b + c));
    expect(Math.abs(peak - f0) / f0).toBeLessThan(2e-4);
  });

  it("converges to the continuum TE101 frequency at second order", () => {
    const size = [0.1, 0.06, 0.08] as const;
    const exact = cavityFrequency(size, EPS_R, [1, 0, 1]);
    const errors = [10, 20, 40].map((n) => {
      const dx = size[0] / n;
      const dims = [n, (n * 6) / 10, (n * 8) / 10] as const;
      return Math.abs(yeeCavityFrequency(dims, dx, stableDt(dx), EPS_R, [1, 0, 1]) - exact) / exact;
    });
    expect(errors[0]! / errors[1]!).toBeCloseTo(4, 0);
    expect(errors[1]! / errors[2]!).toBeCloseTo(4, 0);
    expect(errors[2]!).toBeLessThan(3e-4); // 40 cells across 100 mm
    expect(exact).toBeCloseTo(C0 / (2 * Math.sqrt(EPS_R)) * Math.hypot(1 / 0.1, 1 / 0.08), 0);
  });
});
