// The hero's camera, shared by the live hero (hero.ts) and the offline render of its opening
// seconds (scripts/hero-video.ts), so the two agree frame for frame: the scripted opening
// move over a dam break, and the frame shift that keeps the action off centre for a page's
// copy.
import type { OrbitCamera, Vec3 } from "webgpu-compute-kit";
import { clearDistance } from "./director.js";

/** A key of the opening move: simulated seconds from the scene's start, where the camera looks
 * (fractions of the tank), its yaw and pitch, and its distance as a fraction of the tank's
 * length. */
export interface MoveKey {
  t: number;
  target: [number, number, number];
  yaw: number;
  pitch: number;
  distance: number;
}

/** The opening move, a cardinal spline through these (cameraMoveAt). Written for the dam
 * break: the column falls (0-1 s), hits the far wall (1.2-2 s), and the wave that comes back
 * breaks around the middle of the tank (2.5-4 s). */
export const OPENING_MOVE: MoveKey[] = [
  { t: 0.0, target: [0.25, 0.25, 0.5], yaw: 0.95, pitch: 0.16, distance: 0.6 },
  { t: 1.0, target: [0.6, 0.25, 0.5], yaw: 0.55, pitch: 0.16, distance: 0.5 },
  { t: 1.8, target: [0.85, 0.35, 0.5], yaw: 0.15, pitch: 0.2, distance: 0.42 },
  { t: 2.6, target: [0.6, 0.28, 0.5], yaw: -0.4, pitch: 0.14, distance: 0.4 },
  { t: 3.4, target: [0.42, 0.25, 0.5], yaw: -0.8, pitch: 0.14, distance: 0.4 },
  { t: 4.4, target: [0.3, 0.25, 0.5], yaw: -1.05, pitch: 0.2, distance: 0.5 },
];
/** When the opening move ends (simulated seconds). */
export const OPENING_MOVE_SECONDS = OPENING_MOVE[OPENING_MOVE.length - 1]!.t;
/** The eye keeps this far (m) outside the tank on the move. */
export const MOVE_EYE_CLEARANCE = 0.1;

/** The move's camera at time t: a cardinal (Catmull-Rom over time) spline through the keys,
 * so the camera never stops at one. Past the last key: null. */
export function cameraMoveAt(keys: MoveKey[], t: number): Omit<MoveKey, "t"> | null {
  const last = keys[keys.length - 1]!;
  if (t >= last.t) return null;
  let i = 0;
  while (i < keys.length - 2 && t >= keys[i + 1]!.t) i++;
  const k0 = keys[Math.max(i - 1, 0)]!;
  const k1 = keys[i]!;
  const k2 = keys[i + 1]!;
  const k3 = keys[Math.min(i + 2, keys.length - 1)]!;
  const span = k2.t - k1.t;
  const u = Math.min(Math.max((t - k1.t) / span, 0), 1);
  const h00 = (1 + 2 * u) * (1 - u) * (1 - u);
  const h10 = u * (1 - u) * (1 - u);
  const h01 = u * u * (3 - 2 * u);
  const h11 = u * u * (u - 1);
  const hermite = (p0: number, p1: number, p2: number, p3: number) => {
    const m1 = ((p2 - p0) / (k2.t - k0.t)) * span;
    const m2 = ((p3 - p1) / (k3.t - k1.t)) * span;
    return h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2;
  };
  return {
    target: [0, 1, 2].map((a) => hermite(k0.target[a]!, k1.target[a]!, k2.target[a]!, k3.target[a]!)) as [number, number, number],
    yaw: hermite(k0.yaw, k1.yaw, k2.yaw, k3.yaw),
    pitch: hermite(k0.pitch, k1.pitch, k2.pitch, k3.pitch),
    distance: hermite(k0.distance, k1.distance, k2.distance, k3.distance),
  };
}

/** Puts `camera` on the move at scene time t, the eye outside the tank; false once the move
 * is over (the camera is left where it is). */
export function placeOnMove(camera: OrbitCamera, domain: Vec3, t: number, keys: MoveKey[] = OPENING_MOVE): boolean {
  const at = cameraMoveAt(keys, t);
  if (!at) return false;
  camera.target = [at.target[0] * domain[0], at.target[1] * domain[1], at.target[2] * domain[2]];
  camera.yaw = at.yaw;
  camera.pitch = at.pitch;
  camera.distance = Math.max(camera.minDistance, at.distance * domain[0], clearDistance(camera, domain, MOVE_EYE_CLEARANCE));
  return true;
}

/** The aspect the action is framed into when it sits `frameShift` of the frame's width off
 * centre: strictly (the box fits in the part of the frame the shift leaves) or loosely (it
 * may run a little off the far edge: better than a small picture). */
export function framedAspect(aspect: number, frameShift: number, strict = false): number {
  return aspect * Math.max(1 - (strict ? 2 : 1) * Math.abs(frameShift), 0.2);
}

/** How far to move the camera's target along its right so what it looked at lands
 * `frameShift` of the frame's width right of centre (negative: left). */
export function frameShiftOffset(camera: Pick<OrbitCamera, "distance" | "fovY" | "basis">, aspect: number, frameShift: number): Vec3 {
  const halfWidth = camera.distance * Math.tan(camera.fovY / 2) * aspect;
  const right = camera.basis().right;
  const s = -frameShift * 2 * halfWidth;
  return [right[0] * s, right[1] * s, right[2] * s];
}
