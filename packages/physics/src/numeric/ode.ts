/** Adaptive explicit ODE integration in float64: Dormand-Prince 5(4) (the method behind scipy's
 * RK45 and MATLAB's ode45) with per-component mixed tolerances, a maximum step, and a stop
 * callback that sees every accepted step as a segment (y0 -> y1), so a caller can cut a
 * trajectory where it crosses a wall, a surface or a plane and report the exact crossing. */

export type Rhs = (t: number, y: Float64Array, dydt: Float64Array) => void;

export interface Rk45Options {
  rtol?: number;
  atol?: number;
  /** Largest step, in t. */
  hMax?: number;
  /** First step; defaults to hMax / 100. */
  h0?: number;
  /** Hard cap on accepted steps. */
  maxSteps?: number;
  /** Called after each accepted step with the step's endpoints. Return a fraction in (0, 1]
   * to end the integration there (linear cut of the step), or undefined to keep going. */
  stop?: (t0: number, y0: Float64Array, t1: number, y1: Float64Array) => number | undefined;
}

export interface Rk45Result {
  /** Accepted times (first is t0). */
  t: Float64Array;
  /** States, row-major: y[k * n + i]. */
  y: Float64Array;
  steps: number;
  rejected: number;
  /** Why it ended: reached t1, the stop callback fired, or maxSteps. */
  end: "t1" | "stop" | "maxSteps";
}

// Dormand-Prince tableau.
const C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1];
const A = [
  [],
  [1 / 5],
  [3 / 40, 9 / 40],
  [44 / 45, -56 / 15, 32 / 9],
  [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
  [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
  [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
];
const B5 = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0];
const B4 = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40];

/** Integrate y' = f(t, y) from t0 toward t1 (either direction). */
export function rk45(f: Rhs, t0: number, y0: ArrayLike<number>, t1: number, opts: Rk45Options = {}): Rk45Result {
  const n = y0.length;
  const rtol = opts.rtol ?? 1e-8, atol = opts.atol ?? 1e-10;
  const span = t1 - t0, dir = Math.sign(span) || 1;
  const hMax = opts.hMax ?? Math.abs(span);
  let h = Math.min(opts.h0 ?? hMax / 100, hMax);
  const maxSteps = opts.maxSteps ?? 1_000_000;
  const k = Array.from({ length: 7 }, () => new Float64Array(n));
  const y = Float64Array.from(y0), ytmp = new Float64Array(n), y5 = new Float64Array(n);
  const ts: number[] = [t0];
  const ys: number[] = Array.from(y);
  let t = t0, steps = 0, rejected = 0;
  let end: Rk45Result["end"] = "t1";
  f(t, y, k[0]);
  while (dir * (t1 - t) > 0) {
    if (steps >= maxSteps) {
      end = "maxSteps";
      break;
    }
    if (h > Math.abs(t1 - t)) h = Math.abs(t1 - t);
    const hs = dir * h;
    for (let s = 1; s < 7; s++) {
      for (let i = 0; i < n; i++) {
        let acc = y[i];
        const row = A[s];
        for (let j = 0; j < s; j++) acc += hs * row[j] * k[j][i];
        ytmp[i] = acc;
      }
      f(t + C[s] * hs, ytmp, k[s]);
    }
    let err = 0;
    for (let i = 0; i < n; i++) {
      let a5 = y[i], e = 0;
      for (let s = 0; s < 7; s++) {
        a5 += hs * B5[s] * k[s][i];
        e += hs * (B5[s] - B4[s]) * k[s][i];
      }
      y5[i] = a5;
      const sc = atol + rtol * Math.max(Math.abs(y[i]), Math.abs(a5));
      err = Math.max(err, Math.abs(e) / sc);
    }
    if (err <= 1 || h <= 1e-14 * Math.max(1, Math.abs(t))) {
      const tn = t + hs;
      const cut = opts.stop?.(t, y, tn, y5);
      if (cut !== undefined) {
        const fr = Math.min(1, Math.max(0, cut));
        ts.push(t + fr * hs);
        for (let i = 0; i < n; i++) ys.push(y[i] + fr * (y5[i] - y[i]));
        steps++;
        end = "stop";
        break;
      }
      t = tn;
      y.set(y5);
      k[0].set(k[6]); // FSAL
      ts.push(t);
      for (let i = 0; i < n; i++) ys.push(y[i]);
      steps++;
      const fac = err === 0 ? 5 : Math.min(5, Math.max(0.2, 0.9 * Math.pow(err, -0.2)));
      h = Math.min(hMax, h * fac);
    } else {
      rejected++;
      h *= Math.max(0.2, 0.9 * Math.pow(err, -0.25));
    }
  }
  return { t: Float64Array.from(ts), y: Float64Array.from(ys), steps, rejected, end };
}
