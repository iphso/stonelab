/** Cubic interpolating splines in float64: 1-D on any increasing grid, and the tensor-product
 * bicubic on a rectilinear 2-D grid. Not-a-knot ends, which makes the 1-D spline the same
 * interpolant as scipy's CubicSpline and the 2-D one the same as RectBivariateSpline (kx=ky=3,
 * s=0) -- the references most of our Python sides use.
 *
 * The bicubic stores, per node, the value and the spline's fx, fy and fxy (fx from a spline along
 * x, fy along y, fxy along x of fy) and evaluates each cell as a bicubic Hermite patch: for a
 * tensor-product cubic spline that patch IS the spline (each 1-D piece is fixed by its end values
 * and slopes), so evaluation is O(1) with C2 continuity and analytic first and second
 * derivatives -- what Newton searches for critical points and ODE tracing need. */

/** Node slopes of the not-a-knot cubic spline through (x[i], y[i]); n >= 2 (n = 2, 3 degrade to
 * the line / parabola, as scipy does). `stride`/`offset` read y from a strided array. */
export function splineSlopes(
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  out: Float64Array = new Float64Array(x.length),
  stride = 1,
  offset = 0,
  outStride = 1,
  outOffset = 0,
): Float64Array {
  const n = x.length;
  const Y = (i: number) => y[offset + i * stride];
  if (n < 2) throw new Error("splineSlopes: need at least 2 points");
  if (n === 2) {
    const s = (Y(1) - Y(0)) / (x[1] - x[0]);
    out[outOffset] = s;
    out[outOffset + outStride] = s;
    return out;
  }
  if (n === 3) {
    // Parabola through three points.
    const h0 = x[1] - x[0], h1 = x[2] - x[1];
    const d0 = (Y(1) - Y(0)) / h0, d1 = (Y(2) - Y(1)) / h1;
    const c = (d1 - d0) / (h0 + h1); // second-derivative / 2
    out[outOffset] = d0 - c * h0;
    out[outOffset + outStride] = d0 + c * h0;
    out[outOffset + 2 * outStride] = d1 + c * h1;
    return out;
  }
  // Tridiagonal system for the slopes s: a[i] s[i-1] + b[i] s[i] + c[i] s[i+1] = r[i].
  const a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), r = new Float64Array(n);
  const h = (i: number) => x[i + 1] - x[i];
  const d = (i: number) => (Y(i + 1) - Y(i)) / h(i);
  for (let i = 1; i < n - 1; i++) {
    const hl = h(i - 1), hr = h(i);
    a[i] = hr;
    b[i] = 2 * (hl + hr);
    c[i] = hl;
    r[i] = 3 * (hr * d(i - 1) + hl * d(i));
  }
  {
    const h0 = h(0), h1 = h(1);
    b[0] = h1;
    c[0] = h0 + h1;
    r[0] = ((h0 + 2 * (h0 + h1)) * h1 * d(0) + h0 * h0 * d(1)) / (h0 + h1);
  }
  {
    const hl = h(n - 2), hp = h(n - 3);
    a[n - 1] = hl + hp;
    b[n - 1] = hp;
    r[n - 1] = (hl * hl * d(n - 3) + (2 * (hp + hl) + hl) * hp * d(n - 2)) / (hp + hl);
  }
  // Thomas elimination (the not-a-knot rows eliminate stably on the grids we use).
  for (let i = 1; i < n; i++) {
    const m = a[i] / b[i - 1];
    b[i] -= m * c[i - 1];
    r[i] -= m * r[i - 1];
  }
  const s = new Float64Array(n);
  s[n - 1] = r[n - 1] / b[n - 1];
  for (let i = n - 2; i >= 0; i--) s[i] = (r[i] - c[i] * s[i + 1]) / b[i];
  for (let i = 0; i < n; i++) out[outOffset + i * outStride] = s[i];
  return out;
}

/** Index of the cell [x[i], x[i+1]] holding v, clamped to the grid (extrapolates the end cells). */
export function cellIndex(x: ArrayLike<number>, v: number): number {
  const n = x.length;
  if (v <= x[0]) return 0;
  if (v >= x[n - 1]) return n - 2;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (x[mid] <= v) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** 1-D not-a-knot cubic spline. */
export class CubicSpline {
  readonly x: Float64Array;
  readonly y: Float64Array;
  readonly s: Float64Array;
  constructor(x: ArrayLike<number>, y: ArrayLike<number>) {
    if (x.length !== y.length) throw new Error("CubicSpline: x and y differ in length");
    this.x = Float64Array.from(x);
    this.y = Float64Array.from(y);
    this.s = splineSlopes(this.x, this.y);
  }
  /** Value; `deriv` 1 or 2 for derivatives. Extrapolates the end cubics. */
  eval(v: number, deriv: 0 | 1 | 2 = 0): number {
    const i = cellIndex(this.x, v);
    const h = this.x[i + 1] - this.x[i];
    const t = (v - this.x[i]) / h;
    const y0 = this.y[i], y1 = this.y[i + 1], m0 = this.s[i] * h, m1 = this.s[i + 1] * h;
    if (deriv === 0) return hermite(t, y0, y1, m0, m1);
    if (deriv === 1) return hermiteD(t, y0, y1, m0, m1) / h;
    return hermiteDD(t, y0, y1, m0, m1) / (h * h);
  }

  private cum?: Float64Array;
  /** Integral of the spline over [a, b] (b < a gives the negative). The spline counts as zero
   * outside [x0, xN] -- FITPACK's splint convention, which scipy's UnivariateSpline.integral
   * (and so InterpolatedUnivariateSpline) uses. */
  integral(a: number, b: number): number {
    if (b < a) return -this.integral(b, a);
    const x = this.x, n = x.length;
    if (!this.cum) {
      this.cum = new Float64Array(n);
      for (let i = 0; i < n - 1; i++) this.cum[i + 1] = this.cum[i] + this.cellIntegral(i, 1);
    }
    const F = (v: number): number => {
      if (v <= x[0]) return 0;
      if (v >= x[n - 1]) return this.cum![n - 1];
      const i = cellIndex(x, v);
      return this.cum![i] + this.cellIntegral(i, (v - x[i]) / (x[i + 1] - x[i]));
    };
    return F(b) - F(a);
  }

  /** Integral over [x_i, x_i + t h]. */
  private cellIntegral(i: number, t: number): number {
    const h = this.x[i + 1] - this.x[i];
    const y0 = this.y[i], y1 = this.y[i + 1], m0 = this.s[i] * h, m1 = this.s[i + 1] * h;
    const t2 = t * t, t3 = t2 * t, t4 = t3 * t;
    return h * (y0 * (t4 / 2 - t3 + t) + m0 * (t4 / 4 - (2 * t3) / 3 + t2 / 2) + y1 * (-t4 / 2 + t3) + m1 * (t4 / 4 - t3 / 3));
  }
}

function hermite(t: number, y0: number, y1: number, m0: number, m1: number): number {
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * m1;
}
function hermiteD(t: number, y0: number, y1: number, m0: number, m1: number): number {
  const t2 = t * t;
  return (6 * t2 - 6 * t) * y0 + (3 * t2 - 4 * t + 1) * m0 + (-6 * t2 + 6 * t) * y1 + (3 * t2 - 2 * t) * m1;
}
function hermiteDD(t: number, y0: number, y1: number, m0: number, m1: number): number {
  return (12 * t - 6) * y0 + (6 * t - 4) * m0 + (-12 * t + 6) * y1 + (6 * t - 2) * m1;
}

/** Value and derivatives of a 2-D field at a point. */
export interface Eval2 {
  f: number;
  fx: number;
  fy: number;
  fxx: number;
  fyy: number;
  fxy: number;
}

/** Tensor-product not-a-knot bicubic spline on a rectilinear grid. `f` is row-major with x
 * fastest: f[j * nx + i] = f(x[i], y[j]). */
export class BicubicSpline {
  readonly x: Float64Array;
  readonly y: Float64Array;
  readonly nx: number;
  readonly ny: number;
  private readonly f: Float64Array;
  private readonly fx: Float64Array;
  private readonly fy: Float64Array;
  private readonly fxy: Float64Array;

  constructor(x: ArrayLike<number>, y: ArrayLike<number>, f: ArrayLike<number>) {
    this.x = Float64Array.from(x);
    this.y = Float64Array.from(y);
    const nx = (this.nx = x.length), ny = (this.ny = y.length);
    if (f.length !== nx * ny) throw new Error(`BicubicSpline: f has ${f.length} values, grid ${nx}x${ny}`);
    this.f = Float64Array.from(f);
    this.fx = new Float64Array(nx * ny);
    this.fy = new Float64Array(nx * ny);
    this.fxy = new Float64Array(nx * ny);
    for (let j = 0; j < ny; j++) splineSlopes(this.x, this.f, this.fx, 1, j * nx, 1, j * nx);
    for (let i = 0; i < nx; i++) splineSlopes(this.y, this.f, this.fy, nx, i, nx, i);
    for (let j = 0; j < ny; j++) splineSlopes(this.x, this.fy, this.fxy, 1, j * nx, 1, j * nx);
  }

  /** Value and first and second derivatives at (px, py); extrapolates the edge patches. */
  eval(px: number, py: number, out: Eval2 = { f: 0, fx: 0, fy: 0, fxx: 0, fyy: 0, fxy: 0 }): Eval2 {
    const i = cellIndex(this.x, px), j = cellIndex(this.y, py);
    const hx = this.x[i + 1] - this.x[i], hy = this.y[j + 1] - this.y[j];
    const t = (px - this.x[i]) / hx, u = (py - this.y[j]) / hy;
    // Hermite basis and derivatives in t (x) and u (y): [h00, h10, h01, h11].
    const bt = basis(t), bu = basis(u);
    const k00 = j * this.nx + i, k10 = k00 + 1, k01 = k00 + this.nx, k11 = k01 + 1;
    let f = 0, fx = 0, fy = 0, fxx = 0, fyy = 0, fxy = 0;
    // corner (a, b) in {0,1}^2: value basis index 0/2, slope basis index 1/3.
    const corners: [number, number, number][] = [
      [k00, 0, 0],
      [k10, 1, 0],
      [k01, 0, 1],
      [k11, 1, 1],
    ];
    for (const [k, a, b] of corners) {
      const vt = a ? 2 : 0, st = a ? 3 : 1, vu = b ? 2 : 0, su = b ? 3 : 1;
      const cf = this.f[k], cx = this.fx[k] * hx, cy = this.fy[k] * hy, cxy = this.fxy[k] * hx * hy;
      // term(p, q) = cf*Tp[vt]*Uq[vu] + cx*Tp[st]*Uq[vu] + cy*Tp[vt]*Uq[su] + cxy*Tp[st]*Uq[su]
      const term = (T: number[], U: number[]) =>
        cf * T[vt] * U[vu] + cx * T[st] * U[vu] + cy * T[vt] * U[su] + cxy * T[st] * U[su];
      f += term(bt.v, bu.v);
      fx += term(bt.d, bu.v);
      fy += term(bt.v, bu.d);
      fxx += term(bt.dd, bu.v);
      fyy += term(bt.v, bu.dd);
      fxy += term(bt.d, bu.d);
    }
    out.f = f;
    out.fx = fx / hx;
    out.fy = fy / hy;
    out.fxx = fxx / (hx * hx);
    out.fyy = fyy / (hy * hy);
    out.fxy = fxy / (hx * hy);
    return out;
  }

  /** Value only, allocation-free (the hot path for table lookups). */
  value(px: number, py: number): number {
    const i = cellIndex(this.x, px), j = cellIndex(this.y, py);
    const hx = this.x[i + 1] - this.x[i], hy = this.y[j + 1] - this.y[j];
    const t = (px - this.x[i]) / hx, u = (py - this.y[j]) / hy;
    const t2 = t * t, t3 = t2 * t, u2 = u * u, u3 = u2 * u;
    const a0 = 2 * t3 - 3 * t2 + 1, a1 = t3 - 2 * t2 + t, a2 = -2 * t3 + 3 * t2, a3 = t3 - t2;
    const b0 = 2 * u3 - 3 * u2 + 1, b1 = u3 - 2 * u2 + u, b2 = -2 * u3 + 3 * u2, b3 = u3 - u2;
    const nx = this.nx, f = this.f, fx = this.fx, fy = this.fy, fxy = this.fxy;
    const k00 = j * nx + i, k10 = k00 + 1, k01 = k00 + nx, k11 = k01 + 1;
    const hxy = hx * hy;
    return (
      f[k00] * a0 * b0 + fx[k00] * hx * a1 * b0 + fy[k00] * hy * a0 * b1 + fxy[k00] * hxy * a1 * b1 +
      f[k10] * a2 * b0 + fx[k10] * hx * a3 * b0 + fy[k10] * hy * a2 * b1 + fxy[k10] * hxy * a3 * b1 +
      f[k01] * a0 * b2 + fx[k01] * hx * a1 * b2 + fy[k01] * hy * a0 * b3 + fxy[k01] * hxy * a1 * b3 +
      f[k11] * a2 * b2 + fx[k11] * hx * a3 * b2 + fy[k11] * hy * a2 * b3 + fxy[k11] * hxy * a3 * b3
    );
  }
}

function basis(t: number): { v: number[]; d: number[]; dd: number[] } {
  const t2 = t * t, t3 = t2 * t;
  return {
    v: [2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2],
    d: [6 * t2 - 6 * t, 3 * t2 - 4 * t + 1, -6 * t2 + 6 * t, 3 * t2 - 2 * t],
    dd: [12 * t - 6, 6 * t - 4, -12 * t + 6, 6 * t - 2],
  };
}
