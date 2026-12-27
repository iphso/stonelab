import { eyeOf, type CameraValue } from "./timeline.js";

// Camera shake: an impact felt in the frame (a bow slamming into a sea, a wave hitting the ship), as a
// short burst of band-limited jitter in the camera's aim and position that dies away. Keyed by hand
// (ShakeKey: when, how hard) or found in the simulation: impactsFromMotion reads a body's velocity and
// spin per frame (a sim cache's bodies.json) and keys a shake at each peak of its acceleration.

/** One shake: starting at film time `at` (s), `amp` its strength (1: about a degree of aim at the peak),
 * dying away by e every `decay` seconds, its jitter about `freq` Hz. */
export interface ShakeKey {
  at: number;
  amp: number;
  decay?: number;
  freq?: number;
}

/** The shake at an instant: aim offsets (degrees: yaw about the vertical, pitch, roll) and a position
 * offset (m, world). */
export interface ShakeOffset {
  yaw: number;
  pitch: number;
  roll: number;
  pos: [number, number, number];
}

export const SHAKE_DEFAULTS = { decay: 0.25, freq: 7, degrees: 0.8, metres: 0.15, onset: 0.05 } as const;

// Band-limited jitter: three sines per axis at incommensurate multiples of the frequency, their phases
// fixed per axis and per key (a shake is the same every render), normalised to about unit peak.
const PARTIALS = [1, 1.73, 2.91] as const;
const WEIGHTS = [0.55, 0.3, 0.15] as const;
function jitter(t: number, freq: number, seed: number): number {
  let s = 0;
  for (let k = 0; k < 3; k++) {
    const phase = fract(Math.sin((seed + 1) * 12.9898 + k * 78.233) * 43758.5453) * 2 * Math.PI;
    s += WEIGHTS[k]! * Math.sin(2 * Math.PI * freq * PARTIALS[k]! * t + phase);
  }
  return s;
}
const fract = (x: number) => x - Math.floor(x);

/** The envelope of a key at film time t: 0 before it, rising over SHAKE_DEFAULTS.onset, then dying by e
 * every `decay` seconds. */
export function shakeEnvelope(t: number, key: ShakeKey): number {
  const dt = t - key.at;
  if (dt < 0) return 0;
  const rise = Math.min(dt / SHAKE_DEFAULTS.onset, 1);
  return key.amp * rise * Math.exp(-dt / (key.decay ?? SHAKE_DEFAULTS.decay));
}

/** The summed shake of all keys at film time t. */
export function shakeAt(t: number, keys: readonly ShakeKey[]): ShakeOffset {
  const out: ShakeOffset = { yaw: 0, pitch: 0, roll: 0, pos: [0, 0, 0] };
  keys.forEach((key, i) => {
    const e = shakeEnvelope(t, key);
    if (e === 0) return;
    const f = key.freq ?? SHAKE_DEFAULTS.freq, dt = t - key.at, d = SHAKE_DEFAULTS.degrees * e, m = SHAKE_DEFAULTS.metres * e;
    out.yaw += d * 0.6 * jitter(dt, f, 7 * i);
    // (the vertical kick strongest: an impact jolts the frame up and down most)
    out.pitch += d * jitter(dt, f, 7 * i + 1);
    out.roll += d * 0.35 * jitter(dt, f * 0.8, 7 * i + 2);
    out.pos[0] += m * 0.5 * jitter(dt, f, 7 * i + 3);
    out.pos[1] += m * jitter(dt, f, 7 * i + 4);
    out.pos[2] += m * 0.5 * jitter(dt, f, 7 * i + 5);
  });
  return out;
}

type V3 = [number, number, number];
/** A camera (eye, target, up) moved by a shake: the eye offset, the aim turned by yaw and pitch about the
 * eye, and the up vector rolled about the line of sight. */
export function applyShake(eye: readonly number[], target: readonly number[], o: ShakeOffset, up: readonly number[] = [0, 1, 0]): { eye: V3; target: V3; up: V3 } {
  const e: V3 = [eye[0]! + o.pos[0], eye[1]! + o.pos[1], eye[2]! + o.pos[2]];
  let d: V3 = [target[0]! - eye[0]!, target[1]! - eye[1]!, target[2]! - eye[2]!];
  const len = Math.hypot(...d);
  d = d.map((x) => x / len) as V3;
  const rad = Math.PI / 180;
  // yaw about the vertical
  const cy = Math.cos(o.yaw * rad), sy = Math.sin(o.yaw * rad);
  d = [cy * d[0] + sy * d[2], d[1], -sy * d[0] + cy * d[2]];
  // pitch: towards (or away from) the vertical, about the horizontal axis across the view
  const hor = Math.hypot(d[0], d[2]);
  const el = Math.atan2(d[1], hor) + o.pitch * rad;
  const az = Math.atan2(d[2], d[0]);
  d = [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
  // roll: up turned about the line of sight (Rodrigues)
  const r = o.roll * rad, c = Math.cos(r), s = Math.sin(r);
  const k = d, u = up;
  const kxu: V3 = [k[1] * u[2]! - k[2] * u[1]!, k[2] * u[0]! - k[0] * u[2]!, k[0] * u[1]! - k[1] * u[0]!];
  const kdu = k[0] * u[0]! + k[1] * u[1]! + k[2] * u[2]!;
  const upR: V3 = [0, 1, 2].map((i) => u[i]! * c + kxu[i]! * s + k[i]! * kdu * (1 - c)) as V3;
  return { eye: e, target: [e[0] + d[0] * len, e[1] + d[1] * len, e[2] + d[2] * len], up: upR };
}

/** A body's motion per frame: film time (s), its centre's velocity (m/s, world) and spin (rad/s, world). */
export interface BodyMotion {
  t: number;
  v: readonly number[];
  w: readonly number[];
}

/**
 * Shake keys at a body's impacts: its felt acceleration per frame -- the larger of the centre's proper
 * acceleration (|dv/dt + g|, in g) and the spin's angular acceleration times `lever` (m: a point that far
 * from the centre, a bow) -- and a key at each local peak over `threshold` g, as strong as `gain` per g
 * over it (at most `maxAmp`), starting `delay` seconds after the peak frame. Peaks closer than `gap`
 * seconds to a stronger one are merged into it.
 */
export function impactsFromMotion(
  frames: readonly BodyMotion[],
  { threshold = 1.3, gain = 1.2, maxAmp = 2, lever = 20, delay = 0.04, gap = 0.3, gravity = 9.81 }: { threshold?: number; gain?: number; maxAmp?: number; lever?: number; delay?: number; gap?: number; gravity?: number } = {},
): ShakeKey[] {
  const felt: { t: number; g: number }[] = [];
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1]!, b = frames[i]!, dt = b.t - a.t;
    if (!(dt > 0)) continue;
    const acc = [0, 1, 2].map((k) => (b.v[k]! - a.v[k]!) / dt + (k === 1 ? gravity : 0));
    const alpha = Math.hypot(...[0, 1, 2].map((k) => (b.w[k]! - a.w[k]!) / dt));
    felt.push({ t: b.t, g: Math.max(Math.hypot(...acc), alpha * lever) / gravity });
  }
  const peaks = felt.filter((f, i) => f.g > threshold && f.g >= (felt[i - 1]?.g ?? 0) && f.g >= (felt[i + 1]?.g ?? 0));
  peaks.sort((x, y) => y.g - x.g);
  const kept: { t: number; g: number }[] = [];
  for (const p of peaks) if (kept.every((k) => Math.abs(k.t - p.t) >= gap)) kept.push(p);
  return kept.sort((x, y) => x.t - y.t).map((p) => ({ at: p.t + delay, amp: Math.min(gain * (p.g - threshold), maxAmp) }));
}

/** A timeline camera value (orbit: target, azimuth, elevation in degrees) moved by a shake: the aim's yaw
 * and pitch turn the orbit about its eye, the position offset moves eye and target alike. (An orbit camera
 * has no roll: the roll is left out.) */
export function shakeCamera(c: CameraValue, o: ShakeOffset): CameraValue {
  const eye = eyeOf(c);
  // the orbit's view direction is from the eye to the target: azimuth and elevation of the eye about it
  // turn the other way
  const dir = [c.target[0] - eye[0], c.target[1] - eye[1], c.target[2] - eye[2]];
  const moved = applyShake(eye, c.target, { ...o, roll: 0 });
  const nd = [moved.target[0] - moved.eye[0], moved.target[1] - moved.eye[1], moved.target[2] - moved.eye[2]];
  const azOf = (d: number[]) => (Math.atan2(-d[0]!, -d[2]!) * 180) / Math.PI;
  const elOf = (d: number[]) => (Math.asin(-d[1]! / Math.hypot(d[0]!, d[1]!, d[2]!)) * 180) / Math.PI;
  return { ...c, target: moved.target, az: c.az + (azOf(nd) - azOf(dir)), el: c.el + (elOf(nd) - elOf(dir)) };
}
