// Miller-D first-wall contour, poloidal stations along it, and the volumes of the
// normal-offset layers behind it. Same shape law as the OpenMC model of the blanket:
//   R = R0 + a cos(t + asin(delta) sin t),  Z = kappa a sin t   (t CCW from outboard midplane)
// Lengths in metres.

export interface MillerShape { R0: number; a: number; kappa: number; delta: number }

export interface Contour {
  n: number;
  t: Float64Array; // parameter at segment midpoint
  R: Float64Array;
  Z: Float64Array;
  ds: Float64Array; // poloidal arc length of the segment
  nR: Float64Array; // outward unit normal, R component
  curv: Float64Array; // curvature (>0 convex), 1/m
  area: Float64Array; // 2 pi R ds, plasma-facing area of the segment
}

/** Segments uniform in t from t0 to t1 (either direction), evaluated at midpoints. */
export function millerContour(sh: MillerShape, t0: number, t1: number, n: number): Contour {
  const c: Contour = {
    n, t: new Float64Array(n), R: new Float64Array(n), Z: new Float64Array(n), ds: new Float64Array(n),
    nR: new Float64Array(n), curv: new Float64Array(n), area: new Float64Array(n),
  };
  const d = Math.asin(sh.delta), dt = (t1 - t0) / n;
  for (let i = 0; i < n; i++) {
    const t = t0 + (i + 0.5) * dt;
    const phi = t + d * Math.sin(t), p1 = 1 + d * Math.cos(t), p2 = -d * Math.sin(t);
    const R = sh.R0 + sh.a * Math.cos(phi), Z = sh.kappa * sh.a * Math.sin(t);
    const R1 = -sh.a * Math.sin(phi) * p1, Z1 = sh.kappa * sh.a * Math.cos(t);
    const R2 = -sh.a * (Math.cos(phi) * p1 * p1 + Math.sin(phi) * p2), Z2 = -sh.kappa * sh.a * Math.sin(t);
    const sp = Math.hypot(R1, Z1);
    c.t[i] = t; c.R[i] = R; c.Z[i] = Z;
    c.ds[i] = sp * Math.abs(dt);
    c.nR[i] = Z1 / sp;
    c.curv[i] = (R1 * Z2 - Z1 * R2) / (sp * sp * sp);
    c.area[i] = 2 * Math.PI * R * c.ds[i];
  }
  return c;
}

/** Volume of revolution of the band between normal depths x0 and x1 behind the contour:
 * sum 2 pi ds integral (R + x nR)(1 + curv x) dx (exact for a smooth convex curve). */
export function bandVolume(c: Contour, x0: number, x1: number): number {
  let v = 0;
  const d1 = x1 - x0, d2 = (x1 * x1 - x0 * x0) / 2, d3 = (x1 * x1 * x1 - x0 * x0 * x0) / 3;
  for (let i = 0; i < c.n; i++) {
    v += c.ds[i] * (c.R[i] * d1 + (c.R[i] * c.curv[i] + c.nR[i]) * d2 + c.nR[i] * c.curv[i] * d3);
  }
  return 2 * Math.PI * v;
}

export function contourArea(c: Contour): number {
  let a = 0;
  for (let i = 0; i < c.n; i++) a += c.area[i];
  return a;
}

/** Contour points and outward unit normals at the given Miller parameters. */
export function millerPoints(sh: MillerShape, ts: Float64Array): { R: Float64Array; Z: Float64Array; nR: Float64Array; nZ: Float64Array } {
  const n = ts.length, d = Math.asin(sh.delta);
  const R = new Float64Array(n), Z = new Float64Array(n), nR = new Float64Array(n), nZ = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = ts[i], phi = t + d * Math.sin(t), p1 = 1 + d * Math.cos(t);
    const R1 = -sh.a * Math.sin(phi) * p1, Z1 = sh.kappa * sh.a * Math.cos(t), sp = Math.hypot(R1, Z1);
    R[i] = sh.R0 + sh.a * Math.cos(phi); Z[i] = sh.kappa * sh.a * Math.sin(t);
    nR[i] = Z1 / sp; nZ[i] = -R1 / sp;
  }
  return { R, Z, nR, nZ };
}

/** Closest point on the Miller curve to (R, Z): its parameter t (in [0, 2 pi)) and the
 * signed normal distance (positive outside the plasma). Newton on (P(t) - X).P'(t) = 0
 * from the elliptic angle; reliable for points within ~a/2 of the curve. */
export function millerProject(sh: MillerShape, R: number, Z: number): { t: number; d: number } {
  const dd = Math.asin(sh.delta), ka = sh.kappa * sh.a;
  let t = Math.atan2(Z / sh.kappa, R - sh.R0);
  for (let it = 0; it < 30; it++) {
    const phi = t + dd * Math.sin(t), p1 = 1 + dd * Math.cos(t), p2 = -dd * Math.sin(t);
    const Pr = sh.R0 + sh.a * Math.cos(phi), Pz = ka * Math.sin(t);
    const R1 = -sh.a * Math.sin(phi) * p1, Z1 = ka * Math.cos(t);
    const R2 = -sh.a * (Math.cos(phi) * p1 * p1 + Math.sin(phi) * p2), Z2 = -ka * Math.sin(t);
    const g = (Pr - R) * R1 + (Pz - Z) * Z1, gp = R1 * R1 + Z1 * Z1 + (Pr - R) * R2 + (Pz - Z) * Z2;
    const step = g / (gp > 0 ? gp : R1 * R1 + Z1 * Z1);
    t -= step;
    if (Math.abs(step) < 1e-12) break;
  }
  t = ((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  const phi = t + dd * Math.sin(t), p1 = 1 + dd * Math.cos(t);
  const R1 = -sh.a * Math.sin(phi) * p1, Z1 = ka * Math.cos(t), sp = Math.hypot(R1, Z1);
  const d = (R - (sh.R0 + sh.a * Math.cos(phi))) * (Z1 / sp) + (Z - ka * Math.sin(t)) * (-R1 / sp);
  return { t, d };
}
