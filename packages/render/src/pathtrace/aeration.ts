// Aeration: where the liquid's outer surface is torn water full of air (diffuse white-brown in the path
// tracer, pathtrace/liquid.ts), in WGSL and, line for line, in TypeScript (the tests check the TypeScript; the
// two must stay the same).
//
// A surface point is aerated when the water behind it is thin (a sheet or a rope: the density along the
// inward normal, two and four voxels in, stays under the thin band) or when it is a tight crest (its mean
// curvature, from the density's Laplacian less its second derivative along the normal, over its gradient).
// Both are measured along the surface's own normal. The first version tested the density two voxels off
// along the three axes instead; wherever the flood's surface was tilted, the axis samples fell short of the
// bulk and solid water flecked white all over (the leopard blotches on the street flood).

/** What the shader measures at a surface point p (normal n out of the liquid, render voxel v). */
export interface AerationProbe {
  /** The most density at p - 2vn and p - 4vn (0-1). */
  inward: number;
  /** Mean curvature (div n) times the voxel: 2v/R on a ball of radius R; > 0 convex. */
  curvature: number;
  /** The flow's speed there (m/s). */
  speed: number;
}

export interface AerationSettings {
  /** Odds at most (0: off). */
  aeration: number;
  /** The thin band: inward density under it (eased in over 0.25 below) is a sheet. >= 1: no thinness gate. */
  thin: number;
  /** The curvature (times the voxel) at which a crest is fully aerated, from half of it. 0: off. */
  crest: number;
  /** The flow's speed (m/s) from which aeration eases in, full at 1.5x it. 0: any speed. */
  speed: number;
}

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** Aeration's odds at a surface point. */
export function aerationOdds(s: AerationSettings, p: AerationProbe): number {
  if (s.aeration <= 0) return 0;
  let k = s.aeration;
  if (s.speed > 0) k *= smoothstep(s.speed, 1.5 * s.speed, p.speed);
  if (k <= 0 || s.thin >= 1) return k;
  const sheet = 1 - smoothstep(s.thin - 0.25, s.thin, p.inward);
  const crest = s.crest > 0 ? smoothstep(0.5 * s.crest, s.crest, p.curvature) : 0;
  return k * Math.max(sheet, crest);
}

/** Mean curvature times the voxel from density samples e = 2v apart: at p (d0), +-e along x, y, z (axes, as
 * [x+, x-, y+, y-, z+, z-]) and +-e along the outward normal (nOut, nIn). */
export function meanCurvature(d0: number, axes: readonly number[], nOut: number, nIn: number, voxel: number): number {
  const e = 2 * voxel;
  const gx = (axes[0]! - axes[1]!) / (2 * e);
  const gy = (axes[2]! - axes[3]!) / (2 * e);
  const gz = (axes[4]! - axes[5]!) / (2 * e);
  const g = Math.hypot(gx, gy, gz);
  if (g < 1e-6) return 0;
  const lap = (axes.reduce((a, b) => a + b, 0) - 6 * d0) / (e * e);
  const dnn = (nOut + nIn - 2 * d0) / (e * e);
  return (-(lap - dnn) / g) * voxel;
}

/** aerationOdds and meanCurvature in WGSL. The settings: (odds, thin band, crest, speed). */
export const AERATION_WGSL = /* wgsl */ `
fn aerationOdds(s: vec4f, inward: f32, curvature: f32, speed: f32) -> f32 {
  if (s.x <= 0.0) { return 0.0; }
  var k = s.x;
  if (s.w > 0.0) { k = k * smoothstep(s.w, 1.5 * s.w, speed); }
  if (k <= 0.0 || s.y >= 1.0) { return k; }
  let sheet = 1.0 - smoothstep(s.y - 0.25, s.y, inward);
  let crest = select(0.0, smoothstep(0.5 * s.z, s.z, curvature), s.z > 0.0);
  return k * max(sheet, crest);
}
fn meanCurvature(d0: f32, xp: f32, xm: f32, yp: f32, ym: f32, zp: f32, zm: f32, nOut: f32, nIn: f32, voxel: f32) -> f32 {
  let e = 2.0 * voxel;
  let g = length(vec3f(xp - xm, yp - ym, zp - zm) / (2.0 * e));
  if (g < 1e-6) { return 0.0; }
  let lap = (xp + xm + yp + ym + zp + zm - 6.0 * d0) / (e * e);
  let dnn = (nOut + nIn - 2.0 * d0) / (e * e);
  return -(lap - dnn) / g * voxel;
}`;
