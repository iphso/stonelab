// A smooth dielectric interface (water: IOR 1.333) for the path tracer, in WGSL and, line for line, in
// TypeScript (the tests check the TypeScript; the two must stay the same).
//
// At an interface a path either reflects or refracts. It picks one at random, reflecting with odds q,
// and carries the weight that keeps the estimate unbiased: F / q reflected, (1 - F) / (1 - q) refracted
// (F: unpolarized Fresnel reflectance). q = F is plain importance sampling (weight 1 either way); a
// larger q spends more samples on the reflection (the sky and the sun's glint off the water, the bright
// and smooth part of what the eye sees at the first interface). Past the critical angle F = 1: total
// internal reflection, always.

type V3 = [number, number, number];

/** Unpolarized Fresnel reflectance, light going from index n1 into n2, eta = n1 / n2; 1 on total internal
 * reflection (as liquid/render-shaders.ts OPTICS_WGSL `fresnel`). */
export function fresnel(cosI: number, eta: number): number {
  const sinT2 = eta * eta * (1 - cosI * cosI);
  if (sinT2 >= 1) return 1;
  const cosT = Math.sqrt(1 - sinT2);
  const rs = (eta * cosI - cosT) / (eta * cosI + cosT);
  const rp = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (rs * rs + rp * rp);
}

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** WGSL's reflect() and refract() (refract: (0, 0, 0) past the critical angle). */
export function reflect(d: V3, n: V3): V3 {
  const k = 2 * dot(d, n);
  return [d[0] - k * n[0], d[1] - k * n[1], d[2] - k * n[2]];
}
export function refract(d: V3, n: V3, eta: number): V3 {
  const c = dot(n, d);
  const k = 1 - eta * eta * (1 - c * c);
  if (k < 0) return [0, 0, 0];
  const s = eta * c + Math.sqrt(k);
  return [eta * d[0] - s * n[0], eta * d[1] - s * n[1], eta * d[2] - s * n[2]];
}

export interface DielectricEvent {
  dir: V3;
  /** Multiplies the path's throughput. */
  weight: number;
  /** The path went through: it is now on the other side (in the liquid or out of it). */
  crossed: boolean;
}

/** One path meeting the interface: d the path's direction (unit), n the interface's normal pointing out of
 * the liquid (unit), inside whether the path is in the liquid, q the least odds of reflecting (0: q = F),
 * u a uniform random number. */
export function dielectricEvent(d: V3, n: V3, inside: boolean, ior: number, q: number, u: number): DielectricEvent {
  // the normal on the path's side, and the index ratio across
  const s = dot(d, n) < 0 ? 1 : -1;
  const facing: V3 = [n[0] * s, n[1] * s, n[2] * s];
  const eta = inside ? ior : 1 / ior;
  const cosI = Math.min(Math.max(-dot(d, facing), 0), 1);
  const F = fresnel(cosI, eta);
  if (F >= 1) return { dir: reflect(d, facing), weight: 1, crossed: false };
  const p = Math.min(Math.max(Math.max(F, q), 1e-4), 1 - 1e-4);
  if (u < p) return { dir: reflect(d, facing), weight: F / p, crossed: false };
  return { dir: refract(d, facing, eta), weight: (1 - F) / (1 - p), crossed: true };
}

/** dielectricEvent in WGSL (needs OPTICS_WGSL's `fresnel`). */
export const DIELECTRIC_WGSL = /* wgsl */ `
struct Dielectric { dir: vec3f, weight: f32, crossed: bool }
fn dielectricEvent(d: vec3f, n: vec3f, inside: bool, ior: f32, q: f32, u: f32) -> Dielectric {
  let facing = select(-n, n, dot(d, n) < 0.0);
  let eta = select(1.0 / ior, ior, inside);
  let cosI = clamp(-dot(d, facing), 0.0, 1.0);
  let F = fresnel(cosI, eta);
  if (F >= 1.0) { return Dielectric(reflect(d, facing), 1.0, false); }
  let p = clamp(max(F, q), 1e-4, 1.0 - 1e-4);
  if (u < p) { return Dielectric(reflect(d, facing), F / p, false); }
  return Dielectric(refract(d, facing, eta), (1.0 - F) / (1.0 - p), true);
}`;
