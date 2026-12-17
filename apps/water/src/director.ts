import { createStorageBuffer, createUniformBuffer, ReadbackPool, type BoundKernel, type CameraState, type OrbitCamera, type PipelineCache, type Vec3 } from "webgpu-compute-kit";
import type { FlipSolver } from "@stonelab/physics/liquid/solver";

/**
 * The automatic camera: a slow orbit around the tank that keeps the action framed.
 *
 * Camera paths are hard to design by hand but follow a few simple rules, and those rules
 * are all this does:
 *   - Establish, then move. The view it takes over holds for a few seconds first.
 *   - Big loops. The camera circles the tank in one direction at a steady angular speed, so
 *     every side comes round in turn.
 *   - Linger on good views. It slows down where the action reads best: broadside to the
 *     flow (a wave seen side-on, not head-on) and across the action's long axis. It hurries
 *     through poor views but never stops.
 *   - Wide and close shots in turn. The framing breathes slowly between the whole tank (an
 *     establishing shot) and the action alone (a close-up).
 *   - Angle by mood. When the water is calm the camera looks down at the floor's caustics;
 *     when it is moving fast the camera drops low and looks across the waves.
 *   - Nothing jerks. Every quantity follows its goal through a critically damped spring, so
 *     the noisy, irregular measurements below never show as shake.
 *
 * "The action" comes from InterestProbe: moments of a strided sample of the particles,
 * weighted by kinetic energy, read back from the GPU in one small buffer.
 */

/** Particles sampled per measurement: enough for steady moments, few enough to cost nothing. */
const PROBE_THREADS = 128;
const PROBE_SAMPLES = 16384;
/** How many times over vertical motion counts in the action's weight. */
const VERTICAL_WEIGHT = 4;
/** Floats per thread in the reduction (see probeSource) and in the result. */
const MOMENTS = 16;

function probeSource(): string {
  return /* wgsl */ `
struct Probe { count: u32, stride: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> probe: Probe;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> moments: array<f32>;

var<workgroup> sums: array<array<f32, ${MOMENTS}>, ${PROBE_THREADS}>;

// Per sampled live particle (x < 0 marks a deleted one), w = |v|^2 with vertical motion
// counted VERTICAL_WEIGHT times over (splashes, falls and funnels read as action; a steady
// swirl round the tank much less so):
//   0: 1, 1-3: p, 4-6: p^2 (the liquid's centroid and spread),
//   7: w, 8-10: w p, 11-13: w p^2 (the action's), 14-15: w v.xz (its flow).
@compute @workgroup_size(${PROBE_THREADS})
fn main(@builtin(local_invocation_index) t: u32) {
  var m: array<f32, ${MOMENTS}>;
  for (var k = 0u; k < ${PROBE_SAMPLES / PROBE_THREADS}u; k = k + 1u) {
    let i = (k * ${PROBE_THREADS}u + t) * probe.stride;
    if (i >= probe.count) { break; }
    let p = positions[i].xyz;
    let v = velocities[i].xyz;
    if (p.x < 0.0 || any(p != p) || any(v != v)) { continue; }
    let w = dot(v, v) + ${VERTICAL_WEIGHT - 1}.0 * v.y * v.y;
    m[0] += 1.0;
    m[1] += p.x; m[2] += p.y; m[3] += p.z;
    m[4] += p.x * p.x; m[5] += p.y * p.y; m[6] += p.z * p.z;
    m[7] += w;
    m[8] += w * p.x; m[9] += w * p.y; m[10] += w * p.z;
    m[11] += w * p.x * p.x; m[12] += w * p.y * p.y; m[13] += w * p.z * p.z;
    m[14] += w * v.x; m[15] += w * v.z;
  }
  sums[t] = m;
  workgroupBarrier();
  for (var s = ${PROBE_THREADS / 2}u; s > 0u; s = s >> 1u) {
    if (t < s) {
      for (var j = 0u; j < ${MOMENTS}u; j = j + 1u) { sums[t][j] += sums[t + s][j]; }
    }
    workgroupBarrier();
  }
  if (t < ${MOMENTS}u) { moments[t] = sums[0][t]; }
}
`;
}

/** Where the liquid is, and where it is moving fast. */
export interface Interest {
  /** All the liquid: centroid and standard deviation per axis, m. */
  liquidCenter: Vec3;
  liquidSpread: Vec3;
  /** Weighted by kinetic energy: where the action is, and how far it reaches. */
  actionCenter: Vec3;
  actionSpread: Vec3;
  /** Mean action weight (|v|^2, vertical counted VERTICAL_WEIGHT times) over the liquid, m^2/s^2. */
  energy: number;
  /** The action's mean horizontal velocity (energy-weighted), m/s. */
  flow: [number, number];
}

/** Turns the probe's moments into an Interest; null when no particle was sampled. */
export function interestFromMoments(m: ArrayLike<number>): Interest | null {
  const n = m[0]!;
  // A broken simulation (NaN particles) must not poison the camera.
  if (!(n > 0) || !Array.from(m).every(Number.isFinite)) return null;
  const moments = (total: number, first: number, second: number) => {
    const center = [0, 1, 2].map((a) => m[first + a]! / total) as Vec3;
    const spread = [0, 1, 2].map((a) => Math.sqrt(Math.max(m[second + a]! / total - center[a]! ** 2, 0))) as Vec3;
    return { center, spread };
  };
  const liquid = moments(n, 1, 4);
  const w = m[7]!;
  // Perfectly still water has no energy-weighted centroid: the action is the liquid.
  const action = w > 1e-9 * n ? moments(w, 8, 11) : liquid;
  return {
    liquidCenter: liquid.center,
    liquidSpread: liquid.spread,
    actionCenter: action.center,
    actionSpread: action.spread,
    energy: w / n,
    flow: w > 1e-9 * n ? [m[14]! / w, m[15]! / w] : [0, 0],
  };
}

/** Measures a solver's Interest on the GPU (a strided sample of its particles). */
export class InterestProbe {
  private readonly params: GPUBuffer;
  private readonly moments: GPUBuffer;
  private readonly kernel: BoundKernel;
  private inFlight = false;
  private readonly readback: ReadbackPool;
  /** The most recent measurement (live use: see poll). */
  latest: Interest | null = null;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: PipelineCache,
    private readonly solver: FlipSolver,
  ) {
    this.params = createUniformBuffer(device, new ArrayBuffer(16), "probe params");
    this.moments = createStorageBuffer(device, MOMENTS * 4, 0, "probe moments");
    this.readback = new ReadbackPool(device, "probe readback");
    this.kernel = pipelines.bind(pipelines.getPipeline("interest probe", probeSource()), [this.params, solver.positions, solver.velocities, this.moments], "interest probe");
  }

  /** Measures the particles as they are after all work submitted so far. */
  async measure(): Promise<Interest | null> {
    const count = this.solver.numParticles;
    this.device.queue.writeBuffer(this.params, 0, new Uint32Array([count, Math.max(1, Math.floor(count / PROBE_SAMPLES)), 0, 0]));
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.pipelines.run(pass, this.kernel, 1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    const [m] = await this.readback.read([{ buffer: this.moments, byteLength: MOMENTS * 4 }]);
    return interestFromMoments(m!);
  }

  /** Starts a measurement unless one is under way; `latest` updates when it lands (a frame
   * or two later). Never blocks the frame. */
  poll(): void {
    if (this.inFlight) return;
    this.inFlight = true;
    this.measure()
      .then((interest) => {
        if (interest) this.latest = interest;
      })
      .catch(() => {})
      .finally(() => {
        this.inFlight = false;
      });
  }

  destroy(): void {
    this.params.destroy();
    this.moments.destroy();
    this.readback.destroy();
  }
}

/** One full loop around the tank takes about this long (s) at the base speed. */
const LOOP_SECONDS = 50;
/** Yaw speed, in units of the base speed, at the best view and the worst. */
const LINGER_SPEED = 0.25;
const HURRY_SPEED = 2.5;
/** Seconds the camera holds still after taking over, easing into the orbit. */
const HOLD_SECONDS = 5;
/** Period (s) of the wide-to-close breath, and of the pitch's drift. Incommensurate, so
 * the shots don't repeat in lockstep. */
const BREATH_SECONDS = 26;
const PITCH_SECONDS = 37;
/** Pitch (rad) for calm water (looking down at the floor) and lively water (looking across). */
const CALM_PITCH = 0.55;
const LIVELY_PITCH = 0.2;
const PITCH_DRIFT = 0.1;
/** Mean |v|^2 (m^2/s^2) that reads as fully lively. */
const LIVELY_ENERGY = 0.6;
/** How close a close-up gets: the action's box spans this many standard deviations each way,
 * and at least this fraction of the tank's height. */
const CLOSE_SIGMAS = 2;
const CLOSE_MIN = 0.25;
/** The wide shot's top: the water's centroid plus this many standard deviations (at least
 * this fraction of the tank), then this fraction of the way to the top of the glass. */
const WIDE_SIGMAS = 2.5;
const WIDE_MIN = 0.3;
const WIDE_GLASS = 0.35;
/** Spring time constants (s): the measurement's smoothing, the target, the distance, the
 * pitch and the yaw speed. */
const SMOOTH_INTEREST = 0.8;
const SMOOTH_TARGET = 1.2;
const SMOOTH_DISTANCE = 1.6;
const SMOOTH_PITCH = 2.0;
const SMOOTH_YAW_SPEED = 1.5;
/** Room left around the framed box, and around the tank for the eye. */
const FRAME_MARGIN = 1.08;
const EYE_CLEARANCE = 0.08;

/** A critically damped spring towards `goal` with time constant `tau` (Kirmse, "Critically
 * Damped Ease-In/Ease-Out Smoothing", Game Programming Gems 4): no overshoot, continuous
 * velocity. Returns [value, velocity]. */
export function smoothDamp(value: number, velocity: number, goal: number, tau: number, dt: number): [number, number] {
  const omega = 2 / tau;
  const x = omega * dt;
  const decay = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x);
  const change = value - goal;
  const temp = (velocity + omega * change) * dt;
  return [goal + (change + temp) * decay, (velocity - omega * temp) * decay];
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const smoothstep = (lo: number, hi: number, v: number) => {
  const t = clamp((v - lo) / (hi - lo), 0, 1);
  return t * t * (3 - 2 * t);
};

/**
 * Drives an OrbitCamera on its own (see the top of this file). Deterministic: the same
 * measurements and time steps give the same path, so an offline render can use it too.
 */
export interface DirectorOptions {
  /** Turn direction: +1 or -1. */
  turn?: 1 | -1;
  /** How far the framing breathes towards the action: the close-up's share at the widest
   * and the closest (0: the whole tank, 1: the action alone). Default [0, 1]; a hero that
   * should stay on the water rather than the tank asks for [0.7, 1]. The widest share holds
   * from every angle; the rest comes only from good ones. */
  closeness?: [number, number];
}

export class Director {
  private readonly turn: 1 | -1;
  private readonly closeness: [number, number];
  /** Seconds since the director took the camera. */
  private time = 0;
  private interest: Interest | null = null;
  private yawSpeed = 0;
  private yawSpeedVel = 0;
  private pitchVel = 0;
  private distanceVel = 0;
  private targetVel: Vec3 = [0, 0, 0];

  constructor(
    private readonly domain: Vec3,
    options: DirectorOptions | 1 | -1 = {},
  ) {
    const o = typeof options === "number" ? { turn: options } : options;
    this.turn = o.turn ?? 1;
    this.closeness = o.closeness ?? [0, 1];
  }

  /** Starts from wherever the camera is, so taking over never jumps. */
  reset(): void {
    this.time = 0;
    this.interest = null;
    this.yawSpeed = 0;
    this.yawSpeedVel = this.pitchVel = this.distanceVel = 0;
    this.targetVel = [0, 0, 0];
  }

  /** Moves `camera` on by `dt` seconds of viewing time; `measured` is the latest Interest
   * (null: none yet), `aspect` the view's width / height. */
  update(camera: OrbitCamera, measured: Interest | null, dt: number, aspect: number): void {
    if (dt <= 0) return;
    this.time += dt;
    const D = this.domain;
    const tankCenter: Vec3 = [D[0] / 2, D[1] / 2, D[2] / 2];
    const still: Interest = {
      liquidCenter: tankCenter,
      liquidSpread: [D[0] / 4, D[1] / 4, D[2] / 4],
      actionCenter: tankCenter,
      actionSpread: [D[0] / 4, D[1] / 4, D[2] / 4],
      energy: 0,
      flow: [0, 0],
    };
    this.interest = smoothInterest(this.interest ?? measured ?? still, measured ?? this.interest ?? still, 1 - Math.exp(-dt / SMOOTH_INTEREST));
    const it = this.interest;
    const lively = smoothstep(0, LIVELY_ENERGY, it.energy);

    // Yaw: steady loops, slower where the view is good.
    const forward: [number, number] = [-Math.sin(camera.yaw), -Math.cos(camera.yaw)];
    const right: [number, number] = [Math.cos(camera.yaw), -Math.sin(camera.yaw)];
    const [sx, , sz] = it.actionSpread;
    const across = (sx * Math.abs(right[0]) + sz * Math.abs(right[1])) / Math.max(Math.hypot(sx, sz), 1e-6);
    const flowSpeed = Math.hypot(...it.flow);
    const headOn = flowSpeed > 0 ? (forward[0] * it.flow[0] + forward[1] * it.flow[1]) / flowSpeed : 0;
    const flowWeight = flowSpeed / (flowSpeed + 0.3);
    // 1 at the best view, 0 at the worst; squared, so only views near the best linger.
    const quality = mix(across, 1 - headOn * headOn, flowWeight) ** 2;
    const baseSpeed = (2 * Math.PI) / LOOP_SECONDS;
    // An establishing hold: the view it took over plays a few seconds before the orbit sets off.
    const speedGoal = baseSpeed * mix(HURRY_SPEED, LINGER_SPEED, quality) * smoothstep(0, HOLD_SECONDS, this.time);
    [this.yawSpeed, this.yawSpeedVel] = smoothDamp(this.yawSpeed, this.yawSpeedVel, speedGoal, SMOOTH_YAW_SPEED, dt);
    camera.yaw += this.turn * this.yawSpeed * dt;

    // Pitch: down at calm water, across at lively water, drifting a little.
    const pitchGoal = clamp(
      mix(CALM_PITCH, LIVELY_PITCH, lively) + PITCH_DRIFT * Math.sin((2 * Math.PI * this.time) / PITCH_SECONDS),
      camera.minPitch + 0.02,
      Math.min(camera.maxPitch, 1.2),
    );
    [camera.pitch, this.pitchVel] = smoothDamp(camera.pitch, this.pitchVel, pitchGoal, SMOOTH_PITCH, dt);

    // Framing: breathe between the whole tank and the action alone, starting wide. Close-ups
    // only from good angles: from a poor one the camera stays wide while it hurries past.
    const [closeLo, closeHi] = this.closeness;
    const close = closeLo + (closeHi - closeLo) * (0.5 - 0.5 * Math.cos((2 * Math.PI * this.time) / BREATH_SECONDS)) * quality;
    // The wide shot: the tank's footprint, up to the water (and its splashes) and part of
    // the empty glass above, not all of it.
    const waterTop = Math.max(it.liquidCenter[1] + WIDE_SIGMAS * it.liquidSpread[1], it.actionCenter[1] + WIDE_SIGMAS * it.actionSpread[1]);
    const wideTop = mix(clamp(waterTop, WIDE_MIN * D[1], D[1]), D[1], WIDE_GLASS);
    const reach = CLOSE_MIN * D[1];
    const lo: Vec3 = [0, 0, 0];
    const hi: Vec3 = [0, 0, 0];
    for (let a = 0; a < 3; a++) {
      const r = Math.max(CLOSE_SIGMAS * it.actionSpread[a]!, reach);
      lo[a] = mix(0, clamp(it.actionCenter[a]! - r, 0, D[a]!), close);
      hi[a] = mix(a === 1 ? wideTop : D[a]!, clamp(it.actionCenter[a]! + r, 0, D[a]!), close);
    }
    const goal = lo.map((l, a) => (l + hi[a]!) / 2) as Vec3;
    for (let a = 0; a < 3; a++) {
      [camera.target[a], this.targetVel[a]] = smoothDamp(camera.target[a]!, this.targetVel[a]!, goal[a]!, SMOOTH_TARGET, dt);
    }
    // Frame the box from where the target and angles are now.
    const distanceGoal = clamp(camera.distanceToFrame(lo, hi, aspect, FRAME_MARGIN), camera.minDistance, camera.maxDistance);
    [camera.distance, this.distanceVel] = smoothDamp(camera.distance, this.distanceVel, distanceGoal, SMOOTH_DISTANCE, dt);

    // Keep the eye outside the tank (and its water), whatever the springs did.
    const outside = clearDistance(camera, D, EYE_CLEARANCE);
    if (camera.distance < outside) {
      camera.distance = Math.min(outside, camera.maxDistance);
      this.distanceVel = Math.max(this.distanceVel, 0);
    }
  }
}

function smoothInterest(a: Interest, b: Interest, t: number): Interest {
  const v = (x: Vec3, y: Vec3) => x.map((c, i) => mix(c, y[i]!, t)) as Vec3;
  return {
    liquidCenter: v(a.liquidCenter, b.liquidCenter),
    liquidSpread: v(a.liquidSpread, b.liquidSpread),
    actionCenter: v(a.actionCenter, b.actionCenter),
    actionSpread: v(a.actionSpread, b.actionSpread),
    energy: mix(a.energy, b.energy, t),
    flow: [mix(a.flow[0], b.flow[0], t), mix(a.flow[1], b.flow[1], t)],
  };
}

/** The least distance at which the eye, looking at the camera's target from its yaw and
 * pitch, is outside the tank grown by `clearance`: where the ray from the target back
 * towards the eye leaves that box. */
export function clearDistance(camera: Pick<CameraState, "yaw" | "pitch" | "target">, domain: Vec3, clearance: number): number {
  const back: Vec3 = [Math.cos(camera.pitch) * Math.sin(camera.yaw), Math.sin(camera.pitch), Math.cos(camera.pitch) * Math.cos(camera.yaw)];
  let exit = Infinity;
  for (let a = 0; a < 3; a++) {
    const lo = -clearance;
    const hi = domain[a]! + clearance;
    const p = camera.target[a]!;
    if (p < lo || p > hi) return 0;
    if (back[a]! > 1e-9) exit = Math.min(exit, (hi - p) / back[a]!);
    else if (back[a]! < -1e-9) exit = Math.min(exit, (lo - p) / back[a]!);
  }
  return Number.isFinite(exit) ? exit : 0;
}
