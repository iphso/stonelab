// Closed-form and series solutions for fully developed MHD duct flow, used to verify the
// 2-D solver (duct.ts) and as fast paths in their own right.
//
// Nondimensional problem (every module in src/mhd uses it):
//   lengths by a = half-width ALONG the field; field B0 along y; Hartmann walls at y = +-1,
//   side walls (parallel to B) at x = +-lambda, lambda = b/a.
//   u* = u mu / (G a^2) with G = -dp/dz;  b* = induced axial field scaled so that
//     lap u + Ha db/dy = -1,   lap b + Ha du/dy = 0,
//   Ha = B0 a sqrt(sigma/mu).  Walls: u = 0;  thin conducting wall (Walker 1981):
//     c db/dn + b = 0  (n outward, c = sigma_w t_w / (sigma a)); c = 0 insulating (b = 0),
//     c = Infinity perfectly conducting (db/dn = 0).
//   Dimensionless pressure gradient k_p = G / (sigma U B0^2) = 1 / (Ha^2 umean*).
//
// Series (Fourier in x, exact two-exponential solution in y per mode) for walls with
// arbitrary Hartmann-wall conductance c_H and INSULATING side walls: Shercliff (1953) for
// c_H = 0 and Hunt (1965) for c_H > 0 (his case with c_H -> infinity is the classic
// "Hunt's flow" with side-layer jets). Every exponential is written decaying from the wall
// it belongs to, so the modes stay finite at any Ha (checked to Ha = 1e5).

export interface SeriesOptions {
  /** Number of x-modes (default: enough to resolve the side layer, >= 4000). */
  modes?: number;
}

interface Mode { alpha: number; f: number; A: number; B: number; r1: number; r2: number; E1: number; E2: number }

function modes(Ha: number, lambda: number, cH: number, K: number): Mode[] {
  const out: Mode[] = [];
  const h = Ha / 2;
  for (let k = 0; k < K; k++) {
    const alpha = (k + 0.5) * Math.PI / lambda;
    const f = 2 * (k % 2 === 0 ? 1 : -1) / (alpha * lambda);
    const s = Math.sqrt(h * h + alpha * alpha);
    const r1 = alpha * alpha / (s + h);         // = s - h > 0, written without cancellation
    const r2 = -h - s;                           // < 0
    const E1 = Math.exp(-2 * r1), E2 = Math.exp(2 * r2);
    // U = u + b = f/alpha^2 + A e^{r1 (y-1)} + B e^{r2 (y+1)};  u - b = U(-y)
    // u(1) = 0:            A (1 + E1) + B (1 + E2) = -2 f / alpha^2
    // c b'(1) + b(1) = 0:  A [c r1 (1+E1) + (1-E1)] + B [c r2 (1+E2) - (1-E2)] = 0
    const p = f / (alpha * alpha);
    const a11 = 1 + E1, a12 = 1 + E2, rhs1 = -2 * p;
    let a21: number, a22: number;
    if (cH === Infinity) { a21 = r1 * (1 + E1); a22 = r2 * (1 + E2); }
    else { a21 = cH * r1 * (1 + E1) + (1 - E1); a22 = cH * r2 * (1 + E2) - (1 - E2); }
    const det = a11 * a22 - a12 * a21;
    out.push({ alpha, f, A: rhs1 * a22 / det, B: -rhs1 * a21 / det, r1, r2, E1, E2 });
  }
  return out;
}

const defaultModes = (Ha: number, lambda: number) => Math.max(4000, Math.ceil(60 * lambda * Math.sqrt(Math.max(Ha, 1))));

/** Fourier-series solution with insulating side walls and Hartmann-wall conductance cH. */
export class DuctSeries {
  readonly Ha: number;
  readonly lambda: number;
  readonly cH: number;
  private m: Mode[];
  constructor(Ha: number, lambda: number, cH: number, o: SeriesOptions = {}) {
    if (!(Ha > 0)) throw new Error("DuctSeries: Ha must be > 0 (Ha = 0 is the Poiseuille limit; use Ha = 1e-6)");
    this.Ha = Ha; this.lambda = lambda; this.cH = cH;
    this.m = modes(Ha, lambda, cH, o.modes ?? defaultModes(Ha, lambda));
  }

  /** Mean of u* over the cross-section. */
  meanVelocity(): number {
    let s = 0;
    for (const q of this.m) {
      const intU = 2 * q.f / (q.alpha * q.alpha) + q.A * (-Math.expm1(-2 * q.r1)) / q.r1 + q.B * Math.expm1(2 * q.r2) / q.r2;
      s += q.f * intU;
    }
    return s / 4;
  }

  /** k_p = G / (sigma U B^2). */
  kp(): number { return 1 / (this.Ha * this.Ha * this.meanVelocity()); }

  private U(q: Mode, y: number): number { return q.f / (q.alpha * q.alpha) + q.A * Math.exp(q.r1 * (y - 1)) + q.B * Math.exp(q.r2 * (y + 1)); }

  /** u*(x, y) and b*(x, y). */
  at(x: number, y: number): { u: number; b: number } {
    let u = 0, b = 0;
    for (const q of this.m) {
      const c = Math.cos(q.alpha * x);
      const Up = this.U(q, y), Um = this.U(q, -y);
      u += c * 0.5 * (Up + Um);
      b += c * 0.5 * (Up - Um);
    }
    return { u, b };
  }
}

/** 1-D Hartmann flow between walls of conductance c (no net current), exact:
 * umean* = (1 + c)(1 - t/Ha) / (Ha^2 (c + t/Ha)), t = tanh Ha.  Returns 1/umean*, the
 * Hartmann braking coefficient K_H in G a^2/mu = K_H U (K_H -> 3 as Ha -> 0). */
export function hartmannBraking(Ha: number, c: number): number {
  if (Ha < 1e-3) return 3 * (1 + Ha * Ha / 5);   // Poiseuille limit (series of the exact form)
  const t = Math.tanh(Ha);
  if (c === Infinity) return Ha * Ha / (1 - t / Ha);
  return Ha * Ha * (c + t / Ha) / ((1 + c) * (1 - t / Ha));
}

/** Hartmann-flow velocity profile u(y)/umean, exact. */
export function hartmannProfile(Ha: number, y: number): number {
  return (1 - Math.cosh(Ha * y) / Math.cosh(Ha)) / (1 - Math.tanh(Ha) / Ha);
}

/** Poiseuille flow in a rectangle (Ha = 0), series: umean* for half-widths 1 (y) x lambda (x). */
export function poiseuilleMean(lambda: number, K = 2000): number {
  // u* = sum_k f_k/alpha^2 (1 - cosh(alpha y)/cosh(alpha)) cos(alpha x)
  let s = 0;
  for (let k = 0; k < K; k++) {
    const al = (k + 0.5) * Math.PI / lambda, f = 2 * (k % 2 === 0 ? 1 : -1) / (al * lambda);
    s += f * (f / (al * al)) * (2 - 2 * Math.tanh(al) / al) * lambda;
  }
  return s / (4 * lambda);
}

/** High-Ha asymptotes for k_p = G/(sigma U B^2). */
export const asymptotes = {
  /** Insulating rectangular duct (Shercliff 1953), first corrections: Hartmann layers (1/Ha) and
   * side layers (0.851/(lambda sqrt Ha)). The 0.851 is a fit to this module's series at
   * lambda = 0.5-2, Ha = 1e4-1e5 (Shercliff's own constant was not read). */
  shercliff(Ha: number, lambda: number): number {
    return (1 + 1 / Ha + 0.851 / (lambda * Math.sqrt(Ha))) / Ha;
  },
  /** Thin conducting walls, every wall conductance c (lengths by a = field-direction half-width),
   * Ha >> 1 and Ha^-1/2 << c: k_p = c / (1 + c + 1/(3 lambda)) -- core current returning through
   * the Hartmann walls and the side layers/walls (Walker 1981, via Priede, Arlt & Buehler 2016
   * JFM, arXiv:1510.09222 App. A). lambda -> infinity gives the 1-D c/(1+c). */
  thinWall(c: number, lambda: number): number { return c / (1 + c + 1 / (3 * lambda)); },
  /** Same with separate Hartmann (cH) and side (cS) conductances and the side-layer conductance
   * alpha Ha^-1/2 (alpha = 1.1206) kept, valid for cH Ha >> 1:
   * k_p = 1 / [(1 + 1/cH) + 1/(3 lambda (cS + alpha Ha^-1/2))]  (Priede et al. 2016 eqs. A9, A17-A19
   * rearranged; the rearrangement is ours). Covers Hunt-type ducts (cS = 0). */
  thinWallPriede(cH: number, cS: number, lambda: number, Ha: number): number {
    return 1 / ((1 + 1 / cH) + 1 / (3 * lambda * (cS + 1.1206 / Math.sqrt(Ha))));
  },
};
