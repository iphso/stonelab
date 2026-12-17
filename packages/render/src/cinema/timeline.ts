// The film timeline: shots in order, camera keys on one time-aware spline across them, and
// parameters and layer weights keyframed per shot and crossfaded at shot boundaries. Every value is
// a pure function of the film time t, so any frame can be rendered again exactly.
//
// The format is the one a three.js cinema engine of ours plays: shots,
// camera keys { at, target, az, el, dist, fov, ease, cut }, params and layers. This is the same
// logic, typed and without three.js, so the WebGPU renderers here and three.js reels share it.
// Angles in a script are in degrees; `orbitOf` converts a camera value to webgpu-compute-kit's
// OrbitCamera, which uses the same convention: eye = target + dist (cos el sin az, sin el, cos el cos az).

export type Vec3 = [number, number, number];

/** Keyframes in shot-local seconds: [[at, value], ...]. Smoothstep between keys unless ease is "linear". */
export type Keys = [number, number][];
export type ValueSpec = number | boolean | Keys | { keys: Keys; ease?: "linear" | "smooth" };

export interface CameraKey {
  /** Shot-local seconds. */
  at?: number;
  target?: Vec3;
  /** Degrees around the target; alternatively give `pos`. */
  az?: number;
  el?: number;
  dist?: number;
  /** Eye position in world units, in place of az / el / dist. */
  pos?: Vec3;
  /** Vertical field of view, degrees. */
  fov?: number;
  /** The camera comes to rest at this key. */
  ease?: boolean;
  /** A hard cut to this key. */
  cut?: boolean;
}

export interface Shot {
  duration: number;
  id?: string;
  chapter?: string;
  camera?: CameraKey[];
  /** Layer weights (a layer a shot doesn't list has weight 0). */
  layers?: Record<string, ValueSpec>;
  /** Parameters (one a shot doesn't set keeps the previous shot's last value). */
  params?: Record<string, ValueSpec>;
  /** Crossfade into this shot, seconds (default: the timeline's). */
  fade?: number;
  cut?: boolean;
  // Overlay content (title cards, captions) rides along untouched.
  [extra: string]: unknown;
}

export interface TimelineSpec {
  shots: Shot[];
  defaults?: Record<string, ValueSpec>;
  /** Default crossfade between shots, seconds. */
  fade?: number;
}

/** A camera on the spline: target, azimuth and elevation (degrees), distance, fov (degrees). */
export interface CameraValue {
  target: Vec3;
  az: number;
  el: number;
  dist: number;
  fov: number;
}

export interface PlacedShot extends Shot {
  index: number;
  t0: number;
  t1: number;
}

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
export const smooth = (x: number) => {
  x = clamp(x, 0, 1);
  return x * x * (3 - 2 * x);
};

/** A value spec at shot-local time `lt`; undefined when the spec is absent. */
export function evalSpec(spec: ValueSpec | undefined, lt: number): number | undefined {
  if (spec == null) return undefined;
  if (typeof spec === "number" || typeof spec === "boolean") return +spec;
  const keys = Array.isArray(spec) ? spec : spec.keys;
  const ease = Array.isArray(spec) || spec.ease !== "linear" ? smooth : (x: number) => clamp(x, 0, 1);
  if (!keys.length) return 0;
  if (lt <= keys[0]![0]) return keys[0]![1];
  for (let i = 0; i < keys.length - 1; i++) {
    const [a, va] = keys[i]!;
    const [b, vb] = keys[i + 1]!;
    if (lt < b) return lerp(va, vb, ease((lt - a) / Math.max(b - a, 1e-6)));
  }
  return keys[keys.length - 1]![1];
}

function lastOf(spec: ValueSpec): number {
  if (typeof spec === "number" || typeof spec === "boolean") return +spec;
  const keys = Array.isArray(spec) ? spec : spec.keys;
  return keys.length ? keys[keys.length - 1]![1] : 0;
}

interface SplineKey {
  t: number;
  /** target x, y, z, az, el, dist, fov */
  v: number[];
  m: number[];
  ease: boolean;
  cut: boolean;
}

interface Resolved {
  _p: Record<string, ValueSpec>;
  _l: Record<string, ValueSpec>;
}

export class Timeline {
  readonly fade: number;
  readonly shots: (PlacedShot & Resolved)[];
  readonly duration: number;
  readonly byId: Record<string, PlacedShot>;
  readonly chapters: { title: string; t0: number; shot: PlacedShot }[] = [];
  private readonly camKeys: SplineKey[];

  constructor(spec: TimelineSpec) {
    this.fade = spec.fade ?? 1.2;
    let t = 0;
    this.shots = spec.shots.map((s, index) => {
      const o = { ...s, index, t0: t, t1: t + s.duration, _p: {}, _l: s.layers ?? {} };
      t = o.t1;
      return o;
    });
    this.duration = t;
    this.byId = Object.fromEntries(this.shots.filter((s) => s.id).map((s) => [s.id!, s]));
    for (const s of this.shots) if (s.chapter) this.chapters.push({ title: s.chapter, t0: s.t0, shot: s });
    // Params inherit from the previous shot when a shot does not set them; layers do not.
    let prev: Record<string, ValueSpec> = { ...(spec.defaults ?? {}) };
    for (const s of this.shots) {
      const own = s.params ?? {};
      for (const k of new Set([...Object.keys(prev), ...Object.keys(own)])) s._p[k] = k in own ? own[k]! : prev[k]!;
      prev = {};
      for (const k in s._p) prev[k] = lastOf(s._p[k]!);
    }
    this.camKeys = this.buildCamera();
  }

  /** Film time of `dt` seconds into the shot with this id. */
  at(id: string, dt = 0): number {
    const s = this.byId[id];
    if (!s) throw new Error(`no shot ${id}`);
    return s.t0 + dt;
  }

  shotIndex(t: number): number {
    const S = this.shots;
    if (t <= 0) return 0;
    if (t >= this.duration) return S.length - 1;
    let lo = 0;
    let hi = S.length - 1;
    while (lo < hi) {
      const m = (lo + hi + 1) >> 1;
      if (S[m]!.t0 <= t) lo = m;
      else hi = m - 1;
    }
    return lo;
  }

  shot(t: number): PlacedShot {
    return this.shots[this.shotIndex(t)]!;
  }

  /** The crossfaded value of a param ("_p") or layer weight ("_l") at film time t. */
  private value(kind: "_p" | "_l", name: string, t: number, dflt: number): number {
    const S = this.shots;
    const i = this.shotIndex(t);
    const s = S[i]!;
    const v = (sh: Resolved & PlacedShot) => evalSpec(sh[kind][name], t - sh.t0) ?? dflt;
    const F = s.fade ?? this.fade;
    const h = F / 2;
    if (i > 0 && t < s.t0 + h && !s.cut) return lerp(v(S[i - 1]!), v(s), smooth((t - (s.t0 - h)) / F));
    if (i < S.length - 1 && t > s.t1 - h && !S[i + 1]!.cut) {
      const n = S[i + 1]!;
      const Fn = n.fade ?? this.fade;
      if (t > s.t1 - Fn / 2) return lerp(v(s), v(n), smooth((t - (s.t1 - Fn / 2)) / Fn));
    }
    return v(s);
  }

  param(name: string, t: number, dflt = 0): number {
    return this.value("_p", name, t, dflt);
  }

  layer(name: string, t: number): number {
    return this.value("_l", name, t, 0);
  }

  private buildCamera(): SplineKey[] {
    const keys: SplineKey[] = [];
    for (const s of this.shots)
      for (const k of s.camera ?? []) {
        const at = k.at ?? 0;
        const tg = k.target ?? [0, 0, 0];
        let az = k.az;
        let el = k.el;
        let dist = k.dist;
        if (k.pos) {
          const d: Vec3 = [k.pos[0] - tg[0], k.pos[1] - tg[1], k.pos[2] - tg[2]];
          dist = Math.hypot(...d);
          el = (Math.asin(d[1] / dist) * 180) / Math.PI;
          az = (Math.atan2(d[0], d[2]) * 180) / Math.PI;
        }
        keys.push({ t: s.t0 + at, v: [tg[0], tg[1], tg[2], az ?? 0, el ?? 10, dist ?? 5, k.fov ?? 30], m: [], ease: !!k.ease, cut: !!k.cut || (!!s.cut && at === 0) });
      }
    keys.sort((a, b) => a.t - b.t);
    // unwrap azimuth so the camera takes the short way round
    for (let i = 1; i < keys.length; i++) {
      let a = keys[i]!.v[3]!;
      const p = keys[i - 1]!.v[3]!;
      while (a - p > 180) a -= 360;
      while (a - p < -180) a += 360;
      keys[i]!.v[3] = a;
    }
    // time-aware Catmull-Rom tangents; zero at ends, eased keys and either side of a cut
    keys.forEach((k, i) => {
      const A = keys[i - 1];
      const B = keys[i + 1];
      const end = !A || !B || k.ease || k.cut || B.cut;
      k.m = k.v.map((_, j) => (end ? 0 : (B.v[j]! - A.v[j]!) / Math.max(B.t - A.t, 1e-6)));
    });
    return keys;
  }

  camera(t: number): CameraValue {
    const K = this.camKeys;
    const pack = (v: number[]): CameraValue => ({ target: [v[0]!, v[1]!, v[2]!], az: v[3]!, el: v[4]!, dist: v[5]!, fov: v[6]! });
    if (!K.length) return pack([0, 1, 0, 0, 10, 5, 30]);
    if (t <= K[0]!.t) return pack(K[0]!.v);
    if (t >= K[K.length - 1]!.t) return pack(K[K.length - 1]!.v);
    let i = 0;
    while (i < K.length - 2 && K[i + 1]!.t <= t) i++;
    const a = K[i]!;
    const b = K[i + 1]!;
    if (b.cut) return pack(a.v);
    const h = b.t - a.t;
    const s = (t - a.t) / h;
    const s2 = s * s;
    const s3 = s2 * s;
    const h00 = 2 * s3 - 3 * s2 + 1;
    const h10 = s3 - 2 * s2 + s;
    const h01 = -2 * s3 + 3 * s2;
    const h11 = s3 - s2;
    return pack(a.v.map((x, j) => h00 * x + h10 * h * a.m[j]! + h01 * b.v[j]! + h11 * h * b.m[j]!));
  }
}

/** A camera value as webgpu-compute-kit OrbitCamera fields (radians). */
export function orbitOf(c: CameraValue): { target: Vec3; yaw: number; pitch: number; distance: number; fovY: number } {
  const rad = Math.PI / 180;
  return { target: [...c.target], yaw: c.az * rad, pitch: c.el * rad, distance: c.dist, fovY: c.fov * rad };
}

/** The eye position of a camera value. */
export function eyeOf(c: CameraValue): Vec3 {
  const az = (c.az * Math.PI) / 180;
  const el = (c.el * Math.PI) / 180;
  return [c.target[0] + c.dist * Math.cos(el) * Math.sin(az), c.target[1] + c.dist * Math.sin(el), c.target[2] + c.dist * Math.cos(el) * Math.cos(az)];
}

/** Adjustments to an app's opening view, for films without camera keys. */
export interface HomeView {
  /** Degrees of yaw per film second (a slow turntable). */
  orbit?: number;
  /** Multiple of the home distance. */
  zoom?: number;
  /** Metres added to the target's height. */
  lift?: number;
}

/** An app's opening orbit view at film time t, adjusted by `view`: for card loops and clip banks
 * where every scene's own framing is the right start. */
export function homeOrbit(
  home: { target: Vec3; yaw: number; pitch: number; distance: number },
  t: number,
  view: HomeView = {},
): { target: Vec3; yaw: number; pitch: number; distance: number } {
  return {
    target: [home.target[0], home.target[1] + (view.lift ?? 0), home.target[2]],
    yaw: home.yaw + ((view.orbit ?? 0) * t * Math.PI) / 180,
    pitch: home.pitch,
    distance: home.distance * (view.zoom ?? 1),
  };
}
