// Tide as an embeddable hero: the live simulation and renderer on one canvas, with the
// water interactions (push it, drop some) but none of the app's panel, URL state or offline
// render. Built as a library (npm run build:lib -> dist-lib/tide-hero.js) for iph.so's
// homepage.
//
// Two ways to run it:
// - a fixed camera on the scene's own view (`orbit: false`, the "calm" scene seen from above):
//   the pointer is a hand on the water -- passing over it stirs it, pressing pushes harder,
//   double-click drops some -- and drifting sources pulse the surface now and then, the way
//   the site's old wave hero worked;
// - an orbiting camera (`orbit: true`, the tank scenes): the auto camera flies round the
//   action, the scene plays again from its start once its water has settled (`replay`), and
//   the action can sit off centre to leave room for a page's copy (`frameShift`);
//   drag the water to push it, drag elsewhere to orbit,
//   pinch to zoom, with the auto camera flying round the action until the user takes over.
//
// Differences from the app (main.ts), all for a page the hero sits on rather than owns: the
// wheel scrolls the page and one-finger vertical swipes do too; no URL parameters or saved
// view; a lost device ends the hero (`lost` resolves) and the page shows its fallback; the
// simulation pauses while the canvas is off screen or the tab hidden.
import { attachOrbitControls, capturePointer, PipelineCache, configureCanvas, requestComputeDevice, type OrbitControls, type Vec3 } from "webgpu-compute-kit";
import { insideSolid, SCENES, seedBall, type SceneKey } from "@stonelab/physics/liquid/scene";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { LiquidRenderer, type Highlight, type PickHit } from "@stonelab/render/liquid/renderer";
import { isLookKey, LOOKS, type LookKey } from "@stonelab/render/liquid/looks";
import { Director, InterestProbe } from "./director.js";
import { framedAspect as framedAspectFor, frameShiftOffset, placeOnMove } from "./hero-camera.js";
import { ResolutionController } from "./resolution.js";
import type { SolverSnapshot } from "@stonelab/physics/liquid/solver";

export type { SceneKey, LookKey };

export interface TideHeroOptions {
  /** Default "calm". */
  scene?: SceneKey;
  /** Grid resolution as a multiple of the scene's own. Default 1, or 0.75 on a phone or a
   * GPU that looks short of memory. */
  detail?: number;
  /** Sky, sun, ground and water. Default: the scene's own look. */
  look?: LookKey;
  /** Orbit, pan and pinch with the pointer (default: false for the calm scene, else true).
   * False: the camera stays on the scene's view and every pointer is a hand on the water. */
  orbit?: boolean;
  /** The camera on its own: true flies round the action without end; "opening" plays the
   * opening move (`openingMove`) and then holds still where it ends; false never moves it.
   * Default: "opening" with an opening move, else `orbit`. The user takes the camera back by
   * dragging or pinching; a flying camera resumes after `autoCameraResumeAfter` seconds
   * without input. */
  autoCamera?: boolean | "opening";
  autoCameraResumeAfter?: number;
  /** How far the auto camera's framing breathes towards the action: the close-up's share at
   * its widest and its closest (0: the whole tank, 1: the action alone). Default [0.7, 1]:
   * the water, not the tank. */
  closeness?: [number, number];
  /** Where the action sits across the frame: this fraction of the frame's width right of
   * centre (negative: left), so a page can keep its copy clear of it. Default 0. */
  frameShift?: number;
  /** Play the scene again from its start (the picture dips to black, the simulation rewinds,
   * and it comes back up): true, or an object, replays by itself once the water has settled
   * (a dam break is over in seconds); "manual" only on `replay()` or the R key; false never.
   * Default: true for the dam breaks and the flood, false elsewhere. `settledEnergy` is the
   * mean weighted |v|^2 (see TideHeroStatus.energy) below which the water counts as settled,
   * for `settledSeconds`; `maxSeconds` of simulated time replays regardless. */
  replay?: boolean | "manual" | { minSeconds?: number; maxSeconds?: number; settledEnergy?: number; settledSeconds?: number };
  /** A scripted camera move over a dam break's first seconds -- in close, past the splash on
   * the far wall and through the wave that comes back -- before the auto camera takes
   * over; again on every replay. Default: with `replay`. */
  openingMove?: boolean;
  /** Keys: R plays the scene again, S shakes the tank (while the hero is on screen and no
   * text field has the focus). Default true. */
  keys?: boolean;
  /** A pre-rendered video of the scene's opening seconds (scripts/hero-video.ts: the same
   * scene, speed, look and camera move at a detail no GPU draws live), laid over the canvas
   * by the page. The hero plays it, runs the live simulation in step with it underneath, and
   * fades it out at its end onto the live picture. Autoplay refused, or an error: straight
   * to the live picture. */
  intro?: {
    video: HTMLVideoElement;
    /** The fade from the video to the live picture (s). Default 0.6. */
    fadeSeconds?: number;
    /** The video plays once the whole of it can play through (until then it sits paused at
     * its start: the page's loading state); after this long without that, the hero gives it
     * up and goes live. Default 15. */
    loadTimeoutSeconds?: number;
  };
  /** The pointer stirs the water as it passes over it, no press needed (default: !orbit). */
  hoverPush?: boolean;
  /** Drifting sources that pulse the water now and then, within these fractions of the tank
   * along x and z (default when !orbit: the right-hand part, clear of the page's copy). */
  ambient?: false | { x: [number, number]; z: [number, number] };
  /** Simulated seconds per real second (default 0.5: Tide's half-speed default). */
  speed?: number;
  /** Spray, foam and bubbles. Default: off on a phone or a low-memory GPU. */
  whitewater?: boolean;
  /** How the spray is drawn: "neural" (a learned model of droplet clouds, neural-spray.ts) or
   * "sprites" (Tide's discs). Default "neural". */
  spray?: "neural" | "sprites";
  /** The neural spray's look: `droplets` 0..1 (24..400 droplets per spray particle), `size`
   * 0..1 (0.12..1 mm), `sun` 1..8 (the sun on the spray). Defaults 0.5, 0.5, 3. */
  sprayLook?: { droplets?: number; size?: number; sun?: number };
  /** Canvas pixels per CSS pixel at most (default 1.5). */
  maxDevicePixelRatio?: number;
  /** Twice a second: frame rate and simulation figures, for a debug readout. */
  onStatus?: (status: TideHeroStatus) => void;
}

export interface TideHeroStatus {
  fps: number;
  particles: number;
  simTime: number;
  stepsPerFrame: number;
  /** Fraction of the canvas the frame is drawn at (the auto resolution). */
  resolutionScale: number;
  grid: [number, number, number];
  autoCamera: boolean;
  /** The water's mean kinetic energy (|v|^2, vertical motion counted four times over),
   * sampled; NaN until the first measurement lands. */
  energy: number;
  /** Times the scene has been played again from its start. */
  replays: number;
  /** Where the action is (the probe's energy-weighted centre), tank metres. */
  action: [number, number, number];
  /** True while the intro video plays over the live picture. */
  intro: boolean;
}

export interface TideHero {
  /** Resolves with the reason once the GPU device is lost; the hero is dead by then. */
  readonly lost: Promise<string>;
  /** True while the simulation runs (it pauses off screen and in a hidden tab by itself). */
  readonly running: boolean;
  pause(): void;
  resume(): void;
  /** Drops a ball of water somewhere over the scene. */
  drop(): void;
  /** Plays the scene again from its start now (see TideHeroOptions.replay). */
  replay(): void;
  /** Shakes the tank: one period of sideways acceleration along its long axis. */
  shake(): void;
  /** One frame (for automation; the hero runs its own animation frames otherwise). */
  tick(now?: number): void;
  destroy(): void;
}

const MAX_FRAME_TIME = 1 / 30;
const MAX_STEPS_PER_FRAME = 4;
const MAX_FRAMES_IN_FLIGHT = 2;
const FRAME_SMOOTHING = 0.1;
/** The hand when pressed: as the app's. */
const HAND_RADIUS = 0.16;
const HAND_STRENGTH = 0.35;
const HAND_MAX_SPEED = 5;
/** The hand just passing over the water: smaller, and only as strong as it is quick. */
const HOVER_RADIUS = 0.11;
const HOVER_MAX_STRENGTH = 0.18;
const HOVER_FULL_SPEED = 1.2;
const HOVER_MAX_SPEED = 1.6;
/** A hover that has stopped moving stops pushing after this long (ms). */
const HOVER_HOLD_MS = 140;
const DROP_RADIUS = 0.17;
/** Over the calm pool, a drip rather than a bucket. */
const CALM_DROP_RADIUS = 0.09;
/** Ambient pulses: a short downward push (a drip's worth) and the ripple it leaves. */
const PULSE_SECONDS = 0.2;
const PULSE_RADIUS = 0.12;
const PULSE_STRENGTH = 0.2;
const PULSE_SPEED = 0.5;
/** Shake (as the app's): one full sine period of sideways acceleration along x. */
const SHAKE_PERIOD = 0.9;
const SHAKE_ACCEL = 7;
/** A replay's dip to black and back (ms, wall clock). */
const REPLAY_FADE_OUT_MS = 450;
const REPLAY_FADE_IN_MS = 700;
const REPLAY_DEFAULTS = { minSeconds: 3, maxSeconds: 10, settledEnergy: 0.2, settledSeconds: 1.5 };
/** Scenes that are over once their water settles. */
const REPLAYED_SCENES: readonly SceneKey[] = ["dambreak", "double", "flood"];

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A drifting disturbance, as the site's old wave hero had: a resting place in the tank,
 * a slow wander about it, and pulses at random moments (a Poisson process at `rate` Hz). */
interface AmbientSource {
  x: number;
  z: number;
  driftX: number;
  driftZ: number;
  freqX: number;
  freqZ: number;
  phase: number;
  rate: number;
}

function ambientSources(region: { x: [number, number]; z: [number, number] }, seed: number): AmbientSource[] {
  let s = seed >>> 0;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const lerp = (r: [number, number], t: number) => r[0] + (r[1] - r[0]) * t;
  const sources: AmbientSource[] = [];
  for (let k = 0; k < 5; k++) {
    sources.push({
      x: lerp(region.x, 0.15 + 0.7 * rand()),
      z: lerp(region.z, 0.15 + 0.7 * rand()),
      driftX: (region.x[1] - region.x[0]) * (0.04 + 0.05 * rand()),
      driftZ: (region.z[1] - region.z[0]) * (0.05 + 0.06 * rand()),
      freqX: 0.12 + 0.14 * rand(),
      freqZ: 0.1 + 0.14 * rand(),
      phase: rand() * 6.283,
      rate: k === 0 ? 0.22 : 0.35 + 0.35 * rand(),
    });
  }
  return sources;
}

/** Throws when the browser has no usable WebGPU; the page should show its fallback then. */
export async function mountTideHero(canvas: HTMLCanvasElement, options: TideHeroOptions = {}): Promise<TideHero> {
  if (!navigator.gpu) throw new Error("this browser has no WebGPU");
  let resolveLost: (reason: string) => void = () => {};
  const lost = new Promise<string>((resolve) => (resolveLost = resolve));
  let destroyed = false;
  let stop = () => {}; // stopFrames once there are frames: the device can be lost before that

  const { device, isLikelyLowMemory } = await requestComputeDevice({
    optionalFeatures: ["texture-formats-tier1"],
    requiredLimits: { maxStorageBufferBindingSize: 128 << 20, maxBufferSize: 256 << 20, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 },
    onLost: (info) => {
      if (destroyed) return;
      destroyed = true;
      stop();
      resolveLost(`${info.reason}: ${info.message}`);
    },
    onUncapturedError: (error) => console.error("[tide hero] WebGPU error:", error.message),
  });

  const coarse = typeof matchMedia === "function" && matchMedia("(pointer: coarse)").matches;
  const light = isLikelyLowMemory || coarse;
  const sceneKey: SceneKey = options.scene ?? "calm";
  const orbit = options.orbit ?? sceneKey !== "calm";
  const hoverPush = options.hoverPush ?? !orbit;
  const ambientRegion = options.ambient === undefined ? (orbit ? false : { x: [0.38, 0.97] as [number, number], z: [0.08, 0.92] as [number, number] }) : options.ambient;
  const detail = options.detail ?? (light ? 0.75 : 1);
  const playbackSpeed = options.speed ?? 0.5;
  const target = configureCanvas(device, canvas, { maxDevicePixelRatio: options.maxDevicePixelRatio ?? 1.5 });

  const baseRes = SCENES[sceneKey].build().cellsPerMeter;
  const { scene, solver } = createSimulation(device, sceneKey, {
    res: Math.round(baseRes * detail),
    // The calm pool is seen from above and stirred gently: spray would only litter it.
    whitewater: options.whitewater ?? (sceneKey === "calm" ? false : !light),
    // The calm pool is shallow and all surface: particles only near it (narrowband.ts).
    narrowBand: sceneKey === "calm" ? 3 : undefined,
  });
  const lookKey: LookKey = options.look ?? (isLookKey(scene.look) ? (scene.look as LookKey) : "studio");
  const renderer = new LiquidRenderer(device, target.format, solver, scene.glass, { look: LOOKS[lookKey] });
  renderer.sprayMode = options.spray ?? "neural";
  if (renderer.spraySettings) {
    const look = options.sprayLook ?? {};
    renderer.spraySettings.droplets = look.droplets ?? 0.5;
    renderer.spraySettings.size = look.size ?? 0.5;
    renderer.spraySettings.sunBoost = look.sun ?? 3;
  }
  await renderer.ready;
  const domain = domainOf(solver);
  const camera = defaultCamera(domain, scene.view, scene.sea?.roam === true);
  /** The view's centre is moved along the camera's right so the action lands `frameShift`
   * of the frame's width off centre: applied for picking and drawing, taken off while the
   * director and the controls move the camera (they think about the action itself, framed
   * into the part of the frame the shift leaves: `framedAspect`). */
  const frameShift = options.frameShift ?? 0;
  // The opening shot fits its box in strictly; the director's framing may run a little off
  // the far edge (better than a small picture while the water sloshes).
  const framedAspect = (strict = false) => framedAspectFor(target.aspect, frameShift, strict);
  let appliedShift: Vec3 = [0, 0, 0];
  function shiftFrame(on: boolean): void {
    camera.target = [camera.target[0] - appliedShift[0], camera.target[1] - appliedShift[1], camera.target[2] - appliedShift[2]];
    appliedShift = [0, 0, 0];
    if (!on || frameShift === 0) return;
    appliedShift = frameShiftOffset(camera, target.aspect, frameShift);
    camera.target = add(camera.target, appliedShift);
  }
  /** A tank's opening shot: low, nearly broadside, on the water's path rather than the whole
   * tank -- a dam break's column stands at the near end and its wave crosses the frame. The
   * scene's own view, if it has one. */
  function openingView(): void {
    if (scene.view) {
      camera.target = [...scene.view.target];
      camera.yaw = scene.view.yaw;
      camera.pitch = scene.view.pitch;
      camera.distance = scene.view.distance;
      return;
    }
    const [L, H, W] = domain;
    camera.target = [L * 0.6, H * 0.25, W / 2];
    camera.yaw = 0.2;
    camera.pitch = 0.24;
    camera.distance = Math.max(camera.minDistance, camera.distanceToFrame([L * 0.2, 0, 0], [L, H * 0.85, W], framedAspect(true), 1.0));
  }
  if (orbit) openingView();
  /** A fixed camera frames the tank to cover the canvas, whatever its shape: the water fills
   * the frame and the tank's edges stay out of it (a portrait phone sees the middle of it). */
  let coveredAspect = 0;
  function coverFrame(): void {
    if (orbit || target.aspect === coveredAspect) return;
    coveredAspect = target.aspect;
    const tanY = Math.tan(camera.fovY / 2);
    // The view looks down the -z axis of the screen: the tank's z extent spans the height.
    const forHeight = domain[2] / 2 / tanY;
    const forWidth = domain[0] / 2 / (tanY * target.aspect);
    // A little closer still: the camera is a few degrees off vertical, which skews the edges.
    camera.distance = Math.min(forHeight, forWidth) * 0.9;
  }
  /** The resting surface, where the pointer's ray is taken to meet the water (an open sea
   * has one; a tank's water is picked on the GPU instead). */
  const surfaceLevel = scene.sea?.level ?? null;

  // ---- Auto camera ----------------------------------------------------------------------------
  const director = new Director(domain, { closeness: options.closeness ?? [0.7, 1] });
  const probe = new InterestProbe(device, new PipelineCache(device), solver);
  // (The opening move is decided below; "opening" means the camera is automatic only until
  // the move ends.)
  const autoMode = options.autoCamera ?? (options.openingMove ?? (options.replay ?? REPLAYED_SCENES.includes(sceneKey)) !== false ? "opening" : orbit);
  let wantAuto = autoMode !== false;
  const resumeAfter = (options.autoCameraResumeAfter ?? 12) * 1000;
  let autoCamera = wantAuto;
  let autoResumeAt = 0;
  function takeCamera(now: number): void {
    if (autoCamera) {
      autoCamera = false;
      moveDone = true;
      controls?.sync();
    }
    autoResumeAt = now + resumeAfter;
  }

  // ---- The pointer and the hand ---------------------------------------------------------------
  const cursor = { x: 0, y: 0, inside: false, buttons: 0, movedAt: -1e9 };
  let hover: { hit: PickHit | null; x: number; y: number; at: number } = { hit: null, x: 0, y: 0, at: 0 };
  let pickInFlight = false;
  let grab: { pointerId: number; depth: number; position: Vec3; velocity: Vec3 } | null = null;
  /** Where the passing pointer last touched the surface, for its velocity. */
  let trail: { position: Vec3; velocity: Vec3; at: number } | null = null;

  const rayAt = (clientX: number, clientY: number) => {
    const rect = canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    return camera.ray(ndcX, ndcY, target.aspect);
  };
  const margin = 0.02;
  const clampToTank = (p: Vec3): Vec3 => p.map((c, a) => Math.min(Math.max(c, margin), domain[a]! - margin)) as Vec3;
  /** Where the pointer's ray meets the resting surface, if inside the tank. */
  function surfacePoint(clientX: number, clientY: number): Vec3 | null {
    if (surfaceLevel === null) return null;
    const ray = rayAt(clientX, clientY);
    if (Math.abs(ray.direction[1]) < 1e-4) return null;
    const t = (surfaceLevel - ray.origin[1]) / ray.direction[1];
    if (t <= 0) return null;
    const p = add(ray.origin, scale(ray.direction, t));
    if (p[0] < margin || p[0] > domain[0] - margin || p[2] < margin || p[2] > domain[2] - margin) return null;
    return p;
  }
  const hoverIsLiquidAt = (x: number, y: number) =>
    hover.hit?.kind === "liquid" && Math.abs(hover.x - x) + Math.abs(hover.y - y) < 14 && performance.now() - hover.at < 300;

  function refreshHover(): void {
    if (surfaceLevel !== null || pickInFlight || !cursor.inside || grab || destroyed) return;
    pickInFlight = true;
    const { x, y } = cursor;
    renderer
      .pick(rayAt(x, y))
      .then((hit) => {
        hover = { hit, x, y, at: performance.now() };
      })
      .catch(() => {})
      .finally(() => {
        pickInFlight = false;
      });
  }

  /** Takes hold of the water under the pointer, if it is over any. */
  function startGrab(e: PointerEvent): boolean {
    let point: Vec3 | null = null;
    if (surfaceLevel !== null) point = surfacePoint(e.clientX, e.clientY);
    else if (hoverIsLiquidAt(e.clientX, e.clientY)) point = [...hover.hit!.point];
    if (!point) return false;
    const eye = camera.eye;
    grab = {
      pointerId: e.pointerId,
      depth: dot([point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]], camera.basis().forward),
      position: point,
      velocity: trail?.velocity ? [...trail.velocity] : [0, 0, 0],
    };
    capturePointer(canvas, e.pointerId);
    return true;
  }

  let controls: OrbitControls | null = null;
  if (orbit) {
    controls = attachOrbitControls(canvas, camera, {
      // The page keeps the wheel and vertical swipes: the hero is one section of it.
      wheel: false,
      touchAction: "pan-y",
      claimPointer: (e) => {
        if (e.button !== 0 || e.shiftKey || !startGrab(e)) {
          takeCamera(performance.now());
          return false;
        }
        return true;
      },
    });
  } else {
    canvas.style.touchAction = "pan-y";
    canvas.style.cursor = "grab";
  }

  const onPointerDown = (e: PointerEvent) => {
    if (orbit || e.button !== 0) return;
    startGrab(e);
  };
  const onPointerMove = (e: PointerEvent) => {
    cursor.x = e.clientX;
    cursor.y = e.clientY;
    cursor.inside = true;
    cursor.buttons = e.buttons;
    cursor.movedAt = performance.now();
  };
  const onPointerLeave = () => {
    cursor.inside = false;
    trail = null;
  };
  const releaseGrab = (e: PointerEvent) => {
    if (grab && e.pointerId === grab.pointerId) {
      grab = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    }
    cursor.buttons = e.buttons;
  };
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerleave", onPointerLeave);
  canvas.addEventListener("pointerup", releaseGrab);
  canvas.addEventListener("pointercancel", releaseGrab);

  // Drifting sources that pulse the surface now and then (the old hero's disturbances).
  const sources = ambientRegion ? ambientSources(ambientRegion, 0x1a2b3c4d) : [];
  let pulse: { position: Vec3; until: number; velocity: Vec3 } | null = null;
  function updateAmbient(frameDt: number, now: number): void {
    if (sources.length === 0) return;
    const t = now / 1000;
    if (pulse && pulse.until <= t) pulse = null;
    if (pulse) return;
    for (const s of sources) {
      // One chance per frame, at the source's rate.
      if (Math.random() >= s.rate * frameDt) continue;
      const x = s.x + s.driftX * Math.sin(t * s.freqX * 6.283 + s.phase);
      const z = s.z + s.driftZ * Math.cos(t * s.freqZ * 6.283 + s.phase * 0.7);
      const position = clampToTank([x * domain[0], surfaceLevel ?? domain[1] * 0.5, z * domain[2]]);
      // Down, with a little sideways lean, so no two pulses ripple alike.
      const lean = 0.25 * PULSE_SPEED;
      pulse = { position, until: t + PULSE_SECONDS, velocity: [(Math.random() - 0.5) * lean, -PULSE_SPEED, (Math.random() - 0.5) * lean] };
      return;
    }
  }

  /** One hand on the water: the pressed hand, else the passing pointer, else an ambient pulse. */
  function updateHand(frameDt: number, now: number): void {
    const perSimSecond = 1 / (Math.max(frameDt, 1 / 240) * playbackSpeed);
    if (grab) {
      let next: Vec3;
      if (surfaceLevel !== null) next = surfacePoint(cursor.x, cursor.y) ?? grab.position;
      else {
        const ray = rayAt(cursor.x, cursor.y);
        const along = grab.depth / Math.max(dot(ray.direction, camera.basis().forward), 1e-3);
        next = clampToTank(add(ray.origin, scale(ray.direction, along)));
      }
      const raw = scale([next[0] - grab.position[0], next[1] - grab.position[1], next[2] - grab.position[2]], perSimSecond);
      let velocity = grab.velocity.map((v, a) => v + (raw[a]! - v) * 0.5) as Vec3;
      const speed = Math.hypot(...velocity);
      if (speed > HAND_MAX_SPEED) velocity = scale(velocity, HAND_MAX_SPEED / speed);
      grab.position = next;
      grab.velocity = velocity;
      solver.hand = { position: next, velocity, radius: HAND_RADIUS, strength: HAND_STRENGTH };
      return;
    }
    if (hoverPush && cursor.inside && cursor.buttons === 0) {
      const point = surfaceLevel !== null ? surfacePoint(cursor.x, cursor.y) : hoverIsLiquidAt(cursor.x, cursor.y) ? [...hover.hit!.point] as Vec3 : null;
      if (point) {
        const moving = now - cursor.movedAt < HOVER_HOLD_MS;
        if (trail && moving) {
          const raw = scale([point[0] - trail.position[0], point[1] - trail.position[1], point[2] - trail.position[2]], perSimSecond);
          let velocity = trail.velocity.map((v, a) => v + (raw[a]! - v) * 0.45) as Vec3;
          let speed = Math.hypot(...velocity);
          if (speed > HOVER_MAX_SPEED) {
            velocity = scale(velocity, HOVER_MAX_SPEED / speed);
            speed = HOVER_MAX_SPEED;
          }
          trail = { position: point, velocity, at: now };
          const strength = Math.min(HOVER_MAX_STRENGTH, HOVER_MAX_STRENGTH * (speed / HOVER_FULL_SPEED));
          if (strength > 0.01) {
            solver.hand = { position: point, velocity, radius: HOVER_RADIUS, strength };
            return;
          }
        } else {
          trail = { position: point, velocity: trail && !moving ? [0, 0, 0] : [0, 0, 0], at: now };
        }
      } else trail = null;
    }
    if (pulse) {
      solver.hand = { position: pulse.position, velocity: pulse.velocity, radius: PULSE_RADIUS, strength: PULSE_STRENGTH };
      return;
    }
    solver.hand.strength = 0;
  }

  // ---- Dropping water -------------------------------------------------------------------------
  function dropAt(x: number, z: number, surfaceY: number): number {
    const r = sceneKey === "calm" ? CALM_DROP_RADIUS : DROP_RADIUS;
    const center: Vec3 = [
      Math.min(Math.max(x, r + 0.02), domain[0] - r - 0.02),
      Math.min(Math.max(surfaceY + (sceneKey === "calm" ? 0.12 : 0.3), r + 0.02), domain[1] - r - 0.02),
      Math.min(Math.max(z, r + 0.02), domain[2] - r - 0.02),
    ];
    const { positions, velocities } = seedBall(center, r, [0, -1.5, 0], solver.grid, solver.capacity - solver.numParticles, undefined, (p) => insideSolid(scene, p));
    return solver.spawn(positions, velocities);
  }
  const onDoubleClick = (e: MouseEvent) => {
    if (destroyed) return;
    if (surfaceLevel !== null) {
      const p = surfacePoint(e.clientX, e.clientY);
      if (p) dropAt(p[0], p[2], p[1]);
      return;
    }
    void renderer.pick(rayAt(e.clientX, e.clientY)).then((hit) => {
      if (hit && !destroyed) dropAt(hit.point[0], hit.point[2], hit.point[1]);
    });
  };
  canvas.addEventListener("dblclick", onDoubleClick);
  const dropRandom = () => dropAt(domain[0] * (0.15 + 0.7 * Math.random()), domain[2] * (0.25 + 0.5 * Math.random()), surfaceLevel ?? domain[1] * 0.45);

  // ---- Replaying the scene --------------------------------------------------------------------
  const replayWanted = options.replay ?? REPLAYED_SCENES.includes(sceneKey);
  // The automatic replay's settings (null: only on replay() or the key), and the scene's
  // start to rewind to (null: the scene can't be replayed at all).
  const replayCfg = replayWanted === true || typeof replayWanted === "object" ? { ...REPLAY_DEFAULTS, ...(typeof replayWanted === "object" ? replayWanted : {}) } : null;
  let start: SolverSnapshot | null = null;
  if (replayWanted !== false) {
    await solver.syncParticleCount();
    start = solver.snapshot();
  }
  let replays = 0;
  let replaying = false;
  let settledSince = -1;
  /** Dips the picture to black, rewinds the simulation, and brings it back up. */
  function replay(): void {
    if (!start || replaying || destroyed || introPlaying) return;
    replaying = true;
    settledSince = -1;
    const rewind = () => {
      if (destroyed) return;
      solver.restore(start!);
      shake = null;
      if (autoMode === "opening" && !grab && cursor.buttons === 0) autoCamera = wantAuto = true;
      if (autoCamera) {
        shiftFrame(false);
        openingView();
        director.reset();
        moveDone = !openingMove;
      }
      solver.hand.strength = 0;
      grab = null;
      trail = null;
      pulse = null;
      hover = { hit: null, x: 0, y: 0, at: 0 };
      replays++;
      replaying = false;
      canvas.animate([{ opacity: 0 }, { opacity: 1 }], { duration: REPLAY_FADE_IN_MS, easing: "ease-out" });
    };
    if (typeof canvas.animate === "function") {
      const fade = canvas.animate([{ opacity: 1 }, { opacity: 0 }], { duration: REPLAY_FADE_OUT_MS, easing: "ease-in", fill: "forwards" });
      fade.onfinish = () => {
        fade.cancel();
        rewind();
      };
    } else rewind();
  }
  /** Replays once the water has settled for a while, or the scene has run its course. */
  function updateReplay(now: number): void {
    if (!replayCfg || !start || replaying || grab || cursor.buttons !== 0) return;
    const played = solver.simTime - start.simTime;
    if (played >= replayCfg.maxSeconds) {
      replay();
      return;
    }
    const energy = probe.latest?.energy;
    if (played >= replayCfg.minSeconds && energy !== undefined && energy < replayCfg.settledEnergy) {
      if (settledSince < 0) settledSince = now;
      else if (now - settledSince >= replayCfg.settledSeconds * 1000) replay();
    } else settledSince = -1;
  }

  // ---- Shaking the tank -----------------------------------------------------------------------
  const baseGravity: Vec3 = [...solver.gravity];
  let shake: { start: number; sign: number } | null = null;
  let shakeSign = 1;
  function startShake(): void {
    if (destroyed) return;
    shake = { start: solver.simTime, sign: shakeSign };
    shakeSign = -shakeSign;
  }
  function updateGravity(): void {
    solver.gravity = [...baseGravity];
    if (!shake) return;
    const phase = (solver.simTime - shake.start) / SHAKE_PERIOD;
    if (phase >= 1) {
      shake = null;
      return;
    }
    solver.gravity[0] = shake.sign * SHAKE_ACCEL * Math.sin(2 * Math.PI * phase);
  }

  // ---- The opening move -----------------------------------------------------------------------
  const openingMove = options.openingMove ?? start !== null;
  let moveDone = !openingMove;
  /** Puts the camera on the move for the scene's time; false once it is over (the director
   * takes it from there, without a jump). */
  function updateOpeningMove(): boolean {
    if (moveDone) return false;
    if (placeOnMove(camera, domain, solver.simTime - (start?.simTime ?? 0))) return true;
    moveDone = true;
    if (autoMode === "opening") {
      // The move's last shot holds: the camera is the user's from here.
      autoCamera = wantAuto = false;
      controls?.sync();
    } else director.reset();
    return false;
  }

  // ---- The intro video -------------------------------------------------------------------------
  const intro = options.intro ?? null;
  const introFade = intro?.fadeSeconds ?? 0.6;
  let introPlaying = false;
  /** The video's end: fades it out onto the live picture (at once, if something went wrong). */
  function endIntro(abrupt: boolean): void {
    if (!introPlaying || !intro) return;
    introPlaying = false;
    const v = intro.video;
    const done = () => {
      v.pause();
      v.hidden = true;
    };
    if (abrupt || typeof v.animate !== "function") done();
    else v.animate([{ opacity: 1 }, { opacity: 0 }], { duration: introFade * 1000, easing: "ease-in-out", fill: "forwards" }).onfinish = done;
    lastFrameAt = performance.now();
  }
  function startIntro(): void {
    if (!intro || !start) return;
    const v = intro.video;
    if (v.ended || v.error) return;
    introPlaying = true;
    v.hidden = false;
    v.addEventListener("ended", () => endIntro(false), { once: true });
    v.addEventListener("error", () => endIntro(true), { once: true });
    const play = () => {
      if (introPlaying && v.paused) v.play().catch(() => endIntro(true));
    };
    if (!v.paused || v.readyState >= HTMLMediaElement.HAVE_ENOUGH_DATA) {
      play();
      return;
    }
    // Not yet buffered: wait for the whole clip (the page shows its loading state), within reason.
    const timer = setTimeout(() => endIntro(true), (intro.loadTimeoutSeconds ?? 15) * 1000);
    v.addEventListener(
      "canplaythrough",
      () => {
        clearTimeout(timer);
        play();
      },
      { once: true },
    );
    if (v.preload !== "auto") {
      v.preload = "auto";
      v.load();
    }
  }
  /** Steps the live simulation to the video's time (bounded, so a slow GPU lags rather than
   * stalls the page) and draws only once the fade is near, when the picture is needed. */
  function tickIntro(frameDt: number): boolean {
    if (!introPlaying || !intro || !start) return false;
    const v = intro.video;
    const behind = start.simTime + v.currentTime * playbackSpeed - solver.simTime;
    if (behind > 0) lastStepsPerFrame = solver.advanceFrame(Math.min(behind, 2 * Math.max(frameDt, 1 / 120) * playbackSpeed), MAX_STEPS_PER_FRAME);
    if (Number.isFinite(v.duration) && v.duration - v.currentTime <= introFade + 0.25) return false;
    return true;
  }

  // ---- Keys -----------------------------------------------------------------------------------
  const onKeyDown = (e: KeyboardEvent) => {
    if (!running || introPlaying || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target as HTMLElement | null;
    if (t && (t.isContentEditable || /^(input|textarea|select)$/i.test(t.tagName))) return;
    if (e.key === "r" || e.key === "R") replay();
    else if (e.key === "s" || e.key === "S") startShake();
    else return;
    e.preventDefault();
  };
  if (options.keys ?? true) document.addEventListener("keydown", onKeyDown);

  // ---- Frame loop -----------------------------------------------------------------------------
  const resolutionController = new ResolutionController();
  let frameId = 0;
  let running = false;
  let wanted = true; // the page's wish; running also needs the canvas visible
  let visible = true;
  let frames = 0;
  let lastReport = performance.now();
  let lastFrameAt = performance.now();
  let lastStepsPerFrame = 0;
  let smoothedFrameTime = 1 / 60;
  let framesInFlight = 0;

  function tick(now: number = performance.now()): void {
    if (destroyed) return;
    const elapsed = (now - lastFrameAt) / 1000;
    const frameDt = Number.isFinite(elapsed) ? Math.min(Math.max(elapsed, 0), 0.1) : 1 / 60;
    const skipped = framesInFlight >= MAX_FRAMES_IN_FLIGHT;
    renderer.resolutionScale = resolutionController.update(now / 1000, skipped);
    if (skipped) return;
    lastFrameAt = now;
    smoothedFrameTime += FRAME_SMOOTHING * (frameDt - smoothedFrameTime);
    target.resize();
    coverFrame();
    if (!autoCamera && wantAuto && autoResumeAt > 0 && now >= autoResumeAt && !grab && cursor.buttons === 0) {
      autoCamera = true;
      autoResumeAt = 0;
      director.reset();
    }
    if (autoCamera || replayCfg) probe.poll();
    shiftFrame(false);
    if (autoCamera) {
      if (!updateOpeningMove()) director.update(camera, probe.latest, frameDt, framedAspect());
    } else controls?.update(frameDt);
    shiftFrame(true);
    if (introPlaying) {
      solver.hand.strength = 0;
      updateGravity();
      if (tickIntro(frameDt)) {
        frames++;
        report(now);
        return;
      }
    } else {
      refreshHover();
      updateAmbient(frameDt, now);
      updateHand(frameDt, now);
      updateGravity();
      lastStepsPerFrame = solver.advanceFrame(Math.min(smoothedFrameTime, MAX_FRAME_TIME) * playbackSpeed, MAX_STEPS_PER_FRAME);
      updateReplay(now);
    }

    let highlight: Highlight | undefined;
    if (grab) highlight = { position: grab.position, radius: HAND_RADIUS, glow: orbit ? 1 : 0.5 };
    else if (orbit && hover.hit?.kind === "liquid" && cursor.inside && cursor.buttons === 0 && hoverIsLiquidAt(cursor.x, cursor.y))
      highlight = { position: hover.hit.point, radius: HAND_RADIUS, glow: 0.45 };
    if (grab) canvas.style.cursor = "grabbing";
    else if (cursor.buttons === 0) canvas.style.cursor = orbit ? (highlight ? "pointer" : "grab") : "crosshair";

    renderer.render(target.context, camera, target.aspect, highlight);
    framesInFlight++;
    void device.queue.onSubmittedWorkDone().then(() => framesInFlight--);
    frames++;
    report(now);
  }
  function report(now: number): void {
    if (options.onStatus && now - lastReport > 500) {
      const g = solver.grid;
      options.onStatus({
        fps: (frames * 1000) / (now - lastReport),
        particles: solver.numParticles,
        simTime: solver.simTime,
        stepsPerFrame: lastStepsPerFrame,
        resolutionScale: renderer.resolutionScale,
        grid: [g.nx, g.ny, g.nz],
        autoCamera,
        energy: probe.latest?.energy ?? NaN,
        replays,
        action: probe.latest ? [...probe.latest.actionCenter] as [number, number, number] : [NaN, NaN, NaN],
        intro: introPlaying,
      });
      frames = 0;
      lastReport = now;
    }
  }
  function frame(now: number): void {
    if (!running) return;
    tick(now);
    frameId = requestAnimationFrame(frame);
  }
  function startFrames(): void {
    if (running || destroyed) return;
    running = true;
    if (introPlaying && intro?.video.paused) intro.video.play().catch(() => endIntro(true));
    lastFrameAt = performance.now();
    lastReport = lastFrameAt;
    frames = 0;
    frameId = requestAnimationFrame(frame);
  }
  function stopFrames(): void {
    if (!running) return;
    running = false;
    if (introPlaying) intro?.video.pause();
    cancelAnimationFrame(frameId);
  }
  stop = stopFrames;
  function settle(): void {
    if (wanted && visible && document.visibilityState !== "hidden") startFrames();
    else stopFrames();
  }

  // Off screen (scrolled past) or in a background tab, the GPU gets a rest.
  const observer = typeof IntersectionObserver === "function" ? new IntersectionObserver(
    (entries) => {
      visible = entries.some((e) => e.isIntersecting);
      settle();
    },
    { threshold: 0.05 },
  ) : null;
  observer?.observe(canvas);
  const onVisibility = () => settle();
  document.addEventListener("visibilitychange", onVisibility);
  startIntro();
  settle();

  return {
    lost,
    get running() {
      return running;
    },
    pause() {
      wanted = false;
      settle();
    },
    resume() {
      wanted = true;
      settle();
    },
    drop: () => void dropRandom(),
    replay,
    shake: startShake,
    tick,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      stopFrames();
      observer?.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      controls?.dispose();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("pointerup", releaseGrab);
      canvas.removeEventListener("pointercancel", releaseGrab);
      canvas.removeEventListener("dblclick", onDoubleClick);
      document.removeEventListener("keydown", onKeyDown);
      endIntro(true);
      probe.destroy();
      for (const b of start?.buffers ?? []) b.destroy();
      renderer.destroy();
      solver.destroy();
      device.destroy();
    },
  };
}
