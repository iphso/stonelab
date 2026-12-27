import { ANISOTROPY_BYTES } from "@stonelab/render/liquid/anisotropy";
import {
  attachOrbitControls,
  capturePointer,
  PipelineCache,
  configureCanvas,
  requestComputeDevice,
  TimestampProfiler,
  type CameraState,
  type LabeledTiming,
  type Vec3,
} from "webgpu-compute-kit";
import * as kit from "webgpu-compute-kit";
import { gridLayout, insideSolid, isLiveScene, SCENES, seedBall, type SceneKey } from "@stonelab/physics/liquid/scene";
import { estimateParticles } from "@stonelab/physics/liquid/seeding";
import { whitewaterCapacity } from "@stonelab/physics/liquid/whitewater";
import { frameCount, renderVideo, type RenderSettings } from "./offline.js";
import { TankMover } from "@stonelab/physics/liquid/relocate";
import { buildSimulation, createSimulation, defaultCamera, domainOf, type SimulationOptions } from "@stonelab/physics/liquid/setup";
import { BAND_HEADROOM, DEFAULT_SETTINGS, NARROW_BAND_DEFAULT, NARROW_BAND_MIN_CELLS, TRANSIENT } from "@stonelab/physics/liquid/solver";
import { LiquidRenderer, type Highlight, type PickHit } from "@stonelab/render/liquid/renderer";
import { fieldFormat, fieldTexelBytes } from "@stonelab/render/liquid/render-shaders";
import { isLookKey, LOOKS, type LookKey } from "@stonelab/render/liquid/looks";
import { SunLight, sunLayout } from "@stonelab/render/liquid/sunlight";
import { Director, InterestProbe } from "./director.js";
import { RESOLUTION_STEPS, ResolutionController } from "./resolution.js";

/** A step's length for the profiler before the solver has chosen one. */
const FRAME_TIME = 1 / 60;
/** The frame loop simulates real time, from the frame interval smoothed over about
 * 1 / FRAME_SMOOTHING frames (rAF timestamps jitter; the raw interval would change the step
 * count frame to frame), and no more than MAX_FRAME_TIME of it per frame: a GPU that can't
 * keep up gives slow motion, not ever more work per frame. */
const FRAME_SMOOTHING = 0.1;
const MAX_FRAME_TIME = 1 / 30;
/** Steps per frame at most (see FlipSolver.advanceFrame). */
const MAX_STEPS_PER_FRAME = 4;
/** Frames submitted but not yet finished on the GPU, at most. A frame beyond this is skipped
 * rather than queued: a queue only adds latency (and staleness to every read-back). */
const MAX_FRAMES_IN_FLIGHT = 2;

/** Reach of the "hand" that pushes the water, in meters. */
const HAND_RADIUS = 0.16;
/** Per-step blend of particle velocity toward the hand's at its centre (see g2pAdvectSource). */
const HAND_STRENGTH = 0.35;
/** The hand can't push faster than this (m/s) -- keeps a flick from demanding a tiny dt. */
const HAND_MAX_SPEED = 5;

/** Shake: one full sine period of sideways acceleration along the tank's long axis. */
const SHAKE_PERIOD = 0.9;
/** Playback speeds: simulated seconds per real second. Slow motion simulates less time per
 * displayed frame (fewer, or the same number of smaller, steps) -- the physics is unchanged. */
const SPEEDS = [1, 0.5, 0.25, 0.125];
const SPEED_LABELS = ["1×", "½×", "¼×", "⅛×"];
const DEFAULT_SPEED = 0.5;
/** Surface tension presets, sigma / rho_liquid in m^3/s^2 (see SolverSettings.surfaceTension). */
const TENSIONS: [string, number][] = [
  ["No surface tension", 0],
  ["Weak surface tension", 0.002],
  ["Medium surface tension", 0.005],
  ["Strong surface tension", 0.015],
];
/** Detail presets: multiples of each scene's own grid resolution (particles grow with the cube,
 * cost a little faster -- see npm run bench:scale). */
const DETAILS: [string, number][] = [
  ["Standard detail", 1],
  ["High detail", 1.5],
  ["Ultra detail", 2],
  ["Extreme detail", 2.5],
];
/** High detail by default. Glugging stays at standard: its step is capillary-limited
 * (dt ~ dx^1.5), so its cost grows ~dx^-4.5 and 1.5x would be ~4x the work. So does the
 * whirlpool: its tank holds ~4x the dam break's water (620k particles at standard). */
const DEFAULT_DETAIL = 1.5;
const SCENE_DEFAULT_DETAIL: Partial<Record<SceneKey, number>> = { glug: 1, whirlpool: 1 };
/** Offline render detail choices (multiples of the scene's own resolution, like DETAILS). */
const RENDER_DETAILS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8];
const DEFAULT_RENDER_DETAIL = 3;
/** GPU memory for the estimate, measured (createBuffer and createTexture sizes summed by label
 * in Node, npm run memory, over the dam break at 48 and 80 cells/m, the flood and
 * glugging, 2026-10-08): per grid cell 151-184 B; per particle slot positions + velocities +
 * the solver's transient buffer (TRANSIENT) + tile lists, with the anisotropy's brick lists
 * in ANISOTROPY_BYTES; per surface-grid voxel the u32 density (plus the field texel,
 * fieldTexelBytes, and foam). White water: 32 B a ring slot + its spray list. */
const MEMORY_PER_CELL = 170;
const MEMORY_PER_PARTICLE = 16 + 16 + TRANSIENT.BYTES + 8;
const MEMORY_PER_VOXEL = 4;
/** Of MEMORY_PER_CELL, the surface-tension scratch, which offline runs without tension skip. */
const MEMORY_TENSION_PER_CELL = 28;
/** Past this the estimate warns: more than most GPUs have free. */
const MEMORY_WARN = 16e9;
const SHAKE_ACCEL = 7;

const DROP_RADIUS = 0.17;

/** Settings live in the query string. A restart that changes them (scene, detail) hands them
 * across the reload in sessionStorage too, one-shot: where the page cannot rewrite its own URL
 * (a sandboxed embed), a plain reload still comes back with the new settings. */
const PENDING_KEY = "tide:pending-query";
const query = new URLSearchParams(takePending() ?? location.search);

function takePending(): string | null {
  try {
    const pending = sessionStorage.getItem(PENDING_KEY);
    sessionStorage.removeItem(PENDING_KEY);
    return pending;
  } catch {
    return null;
  }
}

/** Mirrors the settings into the URL, where the page is allowed to. */
function saveQuery(): void {
  try {
    history.replaceState(null, "", "?" + query.toString() + location.hash);
  } catch {
    // Sandboxed: settings still apply for this session.
  }
}

/** Reloads with the current settings. */
function restartWithQuery(): void {
  saveQuery();
  try {
    sessionStorage.setItem(PENDING_KEY, query.toString());
  } catch {
    // No storage: the URL (if it could be saved) carries them.
  }
  location.reload();
}

/** Device losses within a minute that still restart on their own (see onLost). */
const MAX_LOSSES_PER_MINUTE = 2;
const LOSSES_KEY = "tide:device-losses";

/** Notes a device loss now; returns how many there have been in the last minute (kept across
 * the restarts in sessionStorage). */
function recordDeviceLoss(): number {
  const now = Date.now();
  try {
    const times = (JSON.parse(sessionStorage.getItem(LOSSES_KEY) ?? "[]") as number[]).filter((t) => now - t < 60_000);
    times.push(now);
    sessionStorage.setItem(LOSSES_KEY, JSON.stringify(times));
    return times.length;
  } catch {
    // No storage: no way to tell a loop from a one-off; treat it as a one-off.
    return 1;
  }
}

function numberParam(name: string, fallback: number): number {
  const raw = query.get(name);
  const value = raw === null ? NaN : Number(raw);
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

/** The claude.ai artifact viewer's file-save capability, or null anywhere else (a plain page
 * has no `window.claude`; a viewer that cannot serve it resolves null). */
interface ArtifactDownloads {
  save(request: { filename: string; data: Blob }): Promise<{ status: string }>;
}
const artifactDownloads: Promise<ArtifactDownloads | null> = (() => {
  const claude = (window as unknown as { claude?: { use(name: string): Promise<unknown> } }).claude;
  return claude ? (claude.use("downloads") as Promise<ArtifactDownloads | null>).catch(() => null) : Promise.resolve(null);
})();

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

async function main(): Promise<void> {
  const statusEl = document.getElementById("status")!;
  const canvas = document.getElementById("canvas") as HTMLCanvasElement;
  const fail = (message: string) => {
    statusEl.innerHTML = `<span class="warn">${message}</span>`;
  };

  let device: GPUDevice;
  let supportsTimestampQuery = false;
  /** Set while an offline render runs: it takes the GPU's errors (and stops), rather than the
   * status line showing each one. */
  let onGpuError: ((message: string) => void) | null = null;
  try {
    ({ device, supportsTimestampQuery } = await requestComputeDevice({
      // Half the render field where the device can write rg16float (render-shaders.ts FieldFormat).
      optionalFeatures: ["texture-formats-tier1"],
      // High detail levels need big particle and grid buffers: take whatever the adapter allows.
      requiredLimits: { maxStorageBufferBindingSize: 128 << 20, maxBufferSize: 256 << 20, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 },
      onLost: (info) => {
        if (onGpuError) {
          // An offline render reports it and stops; restarting would throw its frames away.
          onGpuError(`the GPU device was lost (${info.reason}): ${info.message}`);
          fail(`GPU device lost (${info.reason}): ${info.message}. Reload, and if it happens again pick a lower Detail.`);
          return;
        }
        // Phones lose the device routinely (backgrounded tab, memory pressure, a driver
        // reset): restart with the same settings, once the page is visible again -- unless it
        // keeps happening, which points at the settings (too much detail for this GPU).
        if (recordDeviceLoss() > MAX_LOSSES_PER_MINUTE) {
          fail(`GPU device lost (${info.reason}): ${info.message}. It keeps happening: pick a lower Detail, then reload.`);
          return;
        }
        fail(`GPU device lost (${info.reason}); restarting…`);
        const restart = () => {
          if (document.visibilityState !== "visible") return;
          document.removeEventListener("visibilitychange", restart);
          setTimeout(restartWithQuery, 500);
        };
        document.addEventListener("visibilitychange", restart);
        restart();
      },
      onUncapturedError: (error) => {
        console.error("[tide] uncaptured WebGPU error:", error.message);
        if (onGpuError) onGpuError(error.message);
        else fail(`WebGPU error: ${error.message}`);
      },
    }));
  } catch (err) {
    // No WebGPU (or no usable adapter) is a browser/platform matter: say how to get it.
    const hint = navigator.gpu
      ? "This browser has WebGPU but found no usable GPU (the GPU or driver may be blocklisted)."
      : "This browser doesn't have WebGPU enabled.";
    fail(
      `${hint} Try a recent Chrome or Edge on Windows, macOS or ChromeOS, or Safari 26. ` +
        `On Linux, Chrome needs chrome://flags/#enable-unsafe-webgpu and #enable-vulkan. ` +
        `Check support at webgpureport.org. (${(err as Error).message})`,
    );
    return;
  }
  const target = configureCanvas(device, canvas, { maxDevicePixelRatio: 1.5 });

  const requested = query.get("scene");
  if (requested !== null && requested in SCENES && !isLiveScene(requested as SceneKey)) {
    fail(`"${SCENES[requested as SceneKey].label}" is too heavy to run live in a browser; it renders offline (npm run film). <a href="?">Other scenes</a>`);
    return;
  }
  const sceneKey: SceneKey = requested !== null && requested in SCENES ? (requested as SceneKey) : "dambreak";
  const detail = query.has("detail") ? Math.max(0.25, numberParam("detail", DEFAULT_DETAIL)) : (SCENE_DEFAULT_DETAIL[sceneKey] ?? DEFAULT_DETAIL);
  const baseRes = SCENES[sceneKey].build().cellsPerMeter;
  // ?res= (cells per meter) overrides the detail preset.
  const liveRes = query.has("res") ? numberParam("res", 32) : Math.round(baseRes * detail);
  /** The URL's simulation settings, at `res` cells per meter (live, or an offline render). */
  const simOptions = (res: number): SimulationOptions => ({
    res,
    cfl: numberParam("cfl", 4),
    iterations: query.has("iters") ? numberParam("iters", 20) : undefined,
    volumeCorrection: query.has("volfix") ? numberParam("volfix", 0) : undefined,
    airDensity: query.has("air") ? numberParam("air", 0.0012) : undefined,
    preconditioner: query.get("precond") === "jacobi" ? "jacobi" : "multigrid",
    adaptivePressure: query.get("adaptive") !== "0",
    pressureTolerance: query.has("tol") ? numberParam("tol", DEFAULT_SETTINGS.pressureTolerance) : undefined,
    sparseGrid: query.get("sparse") !== "0",
    // ?band=3: narrow-band FLIP, particles only within 3 cells of the surface (narrowband.ts).
    narrowBand: query.has("band") ? Math.max(0, Math.round(Number(query.get("band")) || 0)) : undefined,
    // ?tension=0 turns a scene's surface tension off, so not numberParam (which rejects 0).
    surfaceTension: query.has("tension") && Number.isFinite(Number(query.get("tension"))) ? Math.max(0, Number(query.get("tension"))) : undefined,
    // ?foam=0 turns white water off (the panel's checkbox).
    whitewater: query.get("foam") !== "0",
  });
  const { scene, solver } = createSimulation(device, sceneKey, simOptions(liveRes));
  // The look (?look=, looks.ts): switched live, kept across restarts and scene changes.
  let lookKey: LookKey = isLookKey(query.get("look")) ? (query.get("look") as LookKey) : isLookKey(scene.look) ? scene.look : "studio";
  const renderer = new LiquidRenderer(device, target.format, solver, scene.glass, { look: LOOKS[lookKey] });
  statusEl.textContent = "Compiling shaders…";
  await renderer.ready;
  const domain = domainOf(solver);
  const baseGravity: Vec3 = [...solver.gravity];
  const camera = defaultCamera(domain, scene.view, scene.sea?.roam === true);
  // The view persists in the URL (?view=, saved as the camera moves): Restart, a detail change
  // and a reload keep it, so a render or a rerun plays from the angle you set. Reset view
  // returns to the scene's default (the camera's home) and clears it; a scene change drops it.
  const viewString = (s: CameraState) => [...s.target, s.yaw, s.pitch, s.distance].map((v) => +v.toFixed(4)).join(",");
  const savedView = query.get("view")?.split(",").map(Number);
  if (savedView?.length === 6 && savedView.every(Number.isFinite)) {
    const [x, y, z, yaw, pitch, distance] = savedView as [number, number, number, number, number, number];
    camera.setState({ target: [x, y, z], yaw, pitch, distance });
  }
  // Auto camera (director.ts; ?auto=1): flies the camera round the action until the user
  // takes it back by orbiting, panning, zooming or resetting the view.
  const director = new Director(domain);
  const probe = new InterestProbe(device, new PipelineCache(device), solver);
  let autoCamera = false;
  const autoButton = document.getElementById("autoCamera") as HTMLButtonElement;
  function setAutoCamera(on: boolean): void {
    if (on === autoCamera) return;
    autoCamera = on;
    autoButton.setAttribute("aria-pressed", String(on));
    if (on) director.reset();
    // The controls zoom on from wherever the director left the camera.
    else controls.sync();
    if (on) query.set("auto", "1");
    else query.delete("auto");
    saveQuery();
  }
  let lastView = viewString(camera.state());
  let viewSaveAt = 0;
  /** Saves the view once it has stopped changing for a moment (orbiting coasts a little). */
  function persistView(now: number): void {
    const view = viewString(camera.state());
    if (view !== lastView) {
      lastView = view;
      viewSaveAt = now + 400;
    }
    if (viewSaveAt === 0 || now < viewSaveAt) return;
    viewSaveAt = 0;
    if (view === viewString(camera.home)) query.delete("view");
    else query.set("view", view);
    saveQuery();
  }

  // ---- Pointer picking and the "hand" -------------------------------------------------------
  const cursor = { x: 0, y: 0, inside: false, buttons: 0 };
  let hover: { hit: PickHit | null; x: number; y: number; at: number } = { hit: null, x: 0, y: 0, at: 0 };
  let pickInFlight = false;
  let grab: { pointerId: number; depth: number; position: Vec3; velocity: Vec3 } | null = null;

  const rayAt = (clientX: number, clientY: number) => {
    const rect = canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    return camera.ray(ndcX, ndcY, target.aspect);
  };

  const hoverIsLiquidAt = (x: number, y: number) =>
    hover.hit?.kind === "liquid" && Math.abs(hover.x - x) + Math.abs(hover.y - y) < 14 && performance.now() - hover.at < 300;

  /** Keeps one pick in flight for the cursor, so a press can tell water from background. */
  function refreshHover(): void {
    if (pickInFlight || !cursor.inside || grab) return;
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

  const controls = attachOrbitControls(canvas, camera, {
    // Left-press on the water grabs it; anywhere else (or shift/right/middle) moves the camera.
    claimPointer: (e) => {
      if (e.button !== 0 || e.shiftKey || !hoverIsLiquidAt(e.clientX, e.clientY)) {
        // A camera drag: the user takes the camera back.
        setAutoCamera(false);
        return false;
      }
      const point = hover.hit!.point;
      const eye = camera.eye;
      grab = {
        pointerId: e.pointerId,
        depth: dot([point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]], camera.basis().forward),
        position: [...point],
        velocity: [0, 0, 0],
      };
      capturePointer(canvas, e.pointerId);
      return true;
    },
  });

  // Before the controls' own wheel handler (capture), so the zoom starts from the director's
  // distance.
  canvas.addEventListener("wheel", () => setAutoCamera(false), { capture: true, passive: true });
  setAutoCamera(query.get("auto") === "1");

  canvas.addEventListener("pointermove", (e) => {
    cursor.x = e.clientX;
    cursor.y = e.clientY;
    cursor.inside = true;
    cursor.buttons = e.buttons;
  });
  canvas.addEventListener("pointerleave", () => {
    cursor.inside = false;
  });
  const releaseGrab = (e: PointerEvent) => {
    if (grab && e.pointerId === grab.pointerId) {
      grab = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    }
    cursor.buttons = e.buttons;
  };
  canvas.addEventListener("pointerup", releaseGrab);
  canvas.addEventListener("pointercancel", releaseGrab);

  // Playback speed (see SPEEDS; ?speed=0.25), snapped to the nearest offered speed.
  const requestedSpeed = numberParam("speed", DEFAULT_SPEED);
  let playbackSpeed = SPEEDS.reduce((best, s) => (Math.abs(Math.log(s / requestedSpeed)) < Math.abs(Math.log(best / requestedSpeed)) ? s : best));

  /** Moves the hand to where the cursor ray crosses the grab's view-depth plane. */
  function updateHand(frameDt: number): void {
    if (!grab) {
      solver.hand.strength = 0;
      return;
    }
    const ray = rayAt(cursor.x, cursor.y);
    const along = grab.depth / Math.max(dot(ray.direction, camera.basis().forward), 1e-3);
    const margin = 0.02;
    const next = add(ray.origin, scale(ray.direction, along)).map((c, a) => Math.min(Math.max(c, margin), domain[a]! - margin)) as Vec3;
    // Per simulated second: in slow motion the hand's on-screen motion covers less sim time,
    // so the water keeps up with the cursor.
    const raw = scale([next[0] - grab.position[0], next[1] - grab.position[1], next[2] - grab.position[2]], 1 / (Math.max(frameDt, 1 / 240) * playbackSpeed));
    // Smooth the pointer velocity a little, then cap it.
    let velocity = grab.velocity.map((v, a) => v + (raw[a]! - v) * 0.5) as Vec3;
    const speed = Math.hypot(...velocity);
    if (speed > HAND_MAX_SPEED) velocity = scale(velocity, HAND_MAX_SPEED / speed);
    grab.position = next;
    grab.velocity = velocity;
    solver.hand = { position: next, velocity, radius: HAND_RADIUS, strength: HAND_STRENGTH };
  }

  // ---- Adding water and shaking the tank ------------------------------------------------------
  function dropAt(x: number, z: number, surfaceY: number): number {
    const r = DROP_RADIUS;
    const center: Vec3 = [
      Math.min(Math.max(x, r + 0.02), domain[0] - r - 0.02),
      Math.min(Math.max(surfaceY + 0.3, r + 0.02), domain[1] - r - 0.02),
      Math.min(Math.max(z, r + 0.02), domain[2] - r - 0.02),
    ];
    const { positions, velocities } = seedBall(center, r, [0, -1.5, 0], solver.grid, solver.capacity - solver.numParticles, undefined, (p) => insideSolid(scene, p));
    return solver.spawn(positions, velocities);
  }

  canvas.addEventListener("dblclick", (e) => {
    const ray = rayAt(e.clientX, e.clientY);
    void renderer.pick(ray).then((hit) => {
      if (hit) dropAt(hit.point[0], hit.point[2], hit.point[1]);
      else if (renderer.wakes && scene.sea) dropStone(ray.origin, ray.direction);
    });
  });

  // ---- Wakes on the open sea (wakes.ts) ---------------------------------------------------------
  /** A stone where the ray meets the sea's level, sized to how far off that is (so it shows). */
  function dropStone(origin: readonly number[], direction: readonly number[]): void {
    const wakes = renderer.wakes;
    if (!wakes || !scene.sea || direction[1]! >= -1e-4) return;
    const t = (scene.sea.level - origin[1]!) / direction[1]!;
    const x = origin[0]! + direction[0]! * t;
    const z = origin[2]! + direction[2]! * t;
    const radius = Math.min(Math.max(0.01 * t, 0.08), 20);
    wakes.drop(x, z, radius, Math.min(0.4 * radius, 3));
  }
  /** B: a boat circling the sea round where the camera looks, its wake spreading out behind it. */
  function toggleBoat(): void {
    const wakes = renderer.wakes;
    if (!wakes) return;
    if (wakes.boat) {
      wakes.boat = null;
      return;
    }
    const target = camera.state().target;
    const radius = Math.min(Math.max(camera.state().distance * 0.6, 25), 300);
    wakes.boat = { centre: [target[0] + solver.seaOrigin[0], target[2] + solver.seaOrigin[1]], radius, speed: 6, length: 8, beam: 2.6, draft: 0.5 };
  }
  if (query.has("boat")) toggleBoat();

  let shake: { start: number; sign: number } | null = null;
  let shakeSign = 1;
  function startShake(): void {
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
    // The tank accelerating one way pushes the water the other way (an inertial force).
    solver.gravity[0] = shake.sign * SHAKE_ACCEL * Math.sin(2 * Math.PI * phase);
  }

  // ---- Profiling (?profile) -------------------------------------------------------------------
  async function profileOnce(): Promise<LabeledTiming[]> {
    if (!supportsTimestampQuery) throw new Error("this GPU/browser has no timestamp-query support");
    const stepProfiler = new TimestampProfiler(device, 16);
    const renderProfiler = new TimestampProfiler(device, 12);
    solver.step(solver.lastDt || FRAME_TIME, stepProfiler);
    renderer.render(target.context, camera, target.aspect, undefined, renderProfiler);
    const timings = [...(await stepProfiler.readResults()), ...(await renderProfiler.readResults())];
    stepProfiler.destroy();
    renderProfiler.destroy();
    return timings;
  }
  const profiling = query.has("profile");
  let lastProfileAt = 0;
  let profileText = "";

  // ---- UI -------------------------------------------------------------------------------------
  let playing = true;
  const speedSelect = document.getElementById("speed") as HTMLSelectElement;
  SPEEDS.forEach((s, i) => speedSelect.add(new Option(SPEED_LABELS[i]!, String(s), s === playbackSpeed, s === playbackSpeed)));
  const setSpeed = (s: number) => {
    playbackSpeed = s;
    speedSelect.value = String(s);
    // Kept in the URL so it survives Restart and scene changes.
    query.set("speed", String(s));
    saveQuery();
  };
  speedSelect.addEventListener("change", () => setSpeed(Number(speedSelect.value)));

  const whitewaterBox = document.getElementById("whitewater") as HTMLInputElement;
  whitewaterBox.checked = solver.whitewater !== null;
  whitewaterBox.disabled = solver.whitewater === null && query.get("foam") !== "0";
  whitewaterBox.addEventListener("change", () => {
    if (whitewaterBox.checked) query.delete("foam");
    else query.set("foam", "0");
    saveQuery();
    // Built without it (?foam=0): turning it on takes a restart.
    if (!solver.whitewater) restartWithQuery();
    else solver.whitewaterActive = whitewaterBox.checked;
  });

  // Spray: the learned model (neural-spray.ts) unless ?spray=sprites.
  const sprayModeSelect = document.getElementById("sprayMode") as HTMLSelectElement;
  const sprayMode = query.get("spray") === "sprites" ? "sprites" : "neural";
  renderer.sprayMode = sprayMode;
  sprayModeSelect.value = sprayMode;
  sprayModeSelect.disabled = solver.whitewater === null;
  // The neural spray's look (?drops=0..1, ?size=0..1, ?sun=1..8; neural-spray.ts SpraySettings).
  const sprayInputs = [
    [document.getElementById("sprayDrops") as HTMLInputElement, "drops", "droplets", 0.5],
    [document.getElementById("spraySize") as HTMLInputElement, "size", "size", 0.5],
    [document.getElementById("spraySun") as HTMLInputElement, "sun", "sunBoost", 3],
  ] as const;
  const settings = renderer.spraySettings;
  if (settings) {
    for (const [input, key, field, fallback] of sprayInputs) {
      settings[field] = Number(query.get(key) ?? fallback);
      input.value = String(settings[field]);
      input.addEventListener("input", () => {
        settings[field] = Number(input.value);
        query.set(key, input.value);
        saveQuery();
      });
    }
  }
  const syncSprayInputs = () => {
    for (const [input] of sprayInputs) input.disabled = !settings || renderer.sprayMode !== "neural";
  };
  syncSprayInputs();
  sprayModeSelect.addEventListener("change", () => syncSprayInputs());
  sprayModeSelect.addEventListener("change", () => {
    renderer.sprayMode = sprayModeSelect.value === "sprites" ? "sprites" : "neural";
    if (renderer.sprayMode === "sprites") query.set("spray", "sprites");
    else query.delete("spray");
    saveQuery();
  });

  const tensionSelect = document.getElementById("tension") as HTMLSelectElement;
  const tensionOptions = [...TENSIONS];
  if (!tensionOptions.some(([, v]) => v === solver.surfaceTension)) tensionOptions.push([`Surface tension ${solver.surfaceTension}`, solver.surfaceTension]);
  for (const [label, value] of tensionOptions) tensionSelect.add(new Option(label, String(value), value === solver.surfaceTension, value === solver.surfaceTension));
  tensionSelect.addEventListener("change", () => {
    solver.surfaceTension = Number(tensionSelect.value);
    query.set("tension", tensionSelect.value);
    saveQuery();
  });
  const stepSpeed = (direction: 1 | -1) => setSpeed(SPEEDS[Math.min(SPEEDS.length - 1, Math.max(0, SPEEDS.indexOf(playbackSpeed) - direction))]!);
  const playButton = document.getElementById("playPause") as HTMLButtonElement;
  const togglePlay = () => {
    playing = !playing;
    playButton.textContent = playing ? "Pause" : "Play";
  };
  const dropRandom = () => dropAt(domain[0] * (0.15 + 0.7 * Math.random()), domain[2] * (0.25 + 0.5 * Math.random()), domain[1] * 0.45);
  playButton.addEventListener("click", togglePlay);
  (document.getElementById("reset") as HTMLButtonElement).addEventListener("click", restartWithQuery);
  (document.getElementById("shake") as HTMLButtonElement).addEventListener("click", startShake);
  (document.getElementById("drop") as HTMLButtonElement).addEventListener("click", dropRandom);
  const resetView = () => {
    setAutoCamera(false);
    controls.reset();
  };
  (document.getElementById("resetView") as HTMLButtonElement).addEventListener("click", resetView);
  autoButton.addEventListener("click", () => setAutoCamera(!autoCamera));

  const detailSelect = document.getElementById("detail") as HTMLSelectElement;
  const detailOptions = [...DETAILS];
  if (!detailOptions.some(([, v]) => v === detail)) detailOptions.push([`Detail ${detail}×`, detail]);
  for (const [label, value] of detailOptions) detailSelect.add(new Option(label, String(value), value === detail, value === detail));
  detailSelect.addEventListener("change", () => {
    query.set("detail", detailSelect.value);
    query.delete("res");
    restartWithQuery();
  });

  const sceneSelect = document.getElementById("scene") as HTMLSelectElement;
  for (const [key, { label }] of Object.entries(SCENES)) if (isLiveScene(key as SceneKey)) sceneSelect.add(new Option(label, key, key === sceneKey, key === sceneKey));
  sceneSelect.addEventListener("change", () => {
    query.set("scene", sceneSelect.value);
    query.delete("view");
    restartWithQuery();
  });

  const lookSelect = document.getElementById("look") as HTMLSelectElement;
  for (const [key, { label }] of Object.entries(LOOKS)) lookSelect.add(new Option(label, key, key === lookKey, key === lookKey));
  function setLook(key: LookKey): void {
    lookKey = key;
    lookSelect.value = key;
    renderer.setLook(LOOKS[key]);
    if (key === "studio") query.delete("look");
    else query.set("look", key);
    saveQuery();
  }
  lookSelect.addEventListener("change", () => setLook(lookSelect.value as LookKey));

  // Render resolution (upscale.ts, resolution.ts): a fixed fraction of the canvas, or Auto,
  // which lowers it while the GPU can't keep up. Auto is the default on touch devices.
  const resolutionSelect = document.getElementById("resolution") as HTMLSelectElement;
  const defaultResolution = matchMedia("(pointer: coarse)").matches ? "auto" : "1";
  let resolution = query.get("scale") ?? defaultResolution;
  if (resolution !== "auto" && !RESOLUTION_STEPS.includes(Number(resolution))) resolution = defaultResolution;
  resolutionSelect.add(new Option("Auto resolution", "auto"));
  for (const s of RESOLUTION_STEPS) resolutionSelect.add(new Option(`${Math.round(s * 1000) / 10}% resolution`, String(s)));
  resolutionSelect.value = resolution;
  let resolutionController = resolution === "auto" ? new ResolutionController() : null;
  renderer.resolutionScale = resolution === "auto" ? 1 : Number(resolution);
  resolutionSelect.addEventListener("change", () => {
    resolution = resolutionSelect.value;
    resolutionController = resolution === "auto" ? new ResolutionController() : null;
    renderer.resolutionScale = resolution === "auto" ? 1 : Number(resolution);
    if (resolution === defaultResolution) query.delete("scale");
    else query.set("scale", resolution);
    saveQuery();
  });
  /** L: the next look along. */
  const cycleLook = () => {
    const keys = Object.keys(LOOKS) as LookKey[];
    setLook(keys[(keys.indexOf(lookKey) + 1) % keys.length]!);
  };

  // H hides the panel (the auto camera makes a good full-screen view); a small button brings it back.
  const panel = document.getElementById("panel")!;
  const showPanel = document.getElementById("showPanel") as HTMLButtonElement;
  const setPanel = (visible: boolean) => {
    panel.hidden = !visible;
    showPanel.hidden = visible;
  };
  (document.getElementById("hidePanel") as HTMLButtonElement).addEventListener("click", () => setPanel(false));
  showPanel.addEventListener("click", () => setPanel(true));

  // ---- Sailing a roaming tank (scene.sea.roam, roam.ts) ---------------------------------------
  // The arrow keys move the camera across the sea (Shift: faster); the simulated patch follows
  // it, moved by whole cells so it stays centred under the camera's target -- or, for a move
  // too far to follow, fades out and back in where the view settles (relocate.ts).
  const held = new Set<string>();
  const ARROWS = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
  window.addEventListener("keydown", (e) => {
    if (solver.roams && ARROWS.includes(e.key) && !(e.target instanceof HTMLSelectElement)) {
      e.preventDefault();
      held.add(e.key);
    }
    if (e.key === "Shift") held.add("Shift");
  });
  window.addEventListener("keyup", (e) => held.delete(e.key));
  window.addEventListener("blur", () => held.clear());
  /** Metres per second across the sea (with Shift, SAIL_FAST times that). */
  const SAIL_SPEED = 0.6;
  const SAIL_FAST = 3;
  function sail(dt: number): void {
    if (!solver.roams) return;
    const state = camera.state();
    const ahead = (held.has("ArrowUp") ? 1 : 0) - (held.has("ArrowDown") ? 1 : 0);
    const side = (held.has("ArrowRight") ? 1 : 0) - (held.has("ArrowLeft") ? 1 : 0);
    if (ahead !== 0 || side !== 0) {
      // Forward along the view, level; right across it.
      // Faster pulled back: across the screen at about the same rate however far out.
      const reach = Math.max(1, state.distance / 3);
      const speed = SAIL_SPEED * reach * (held.has("Shift") ? SAIL_FAST : 1) * dt / Math.hypot(ahead, side);
      const [s, c] = [Math.sin(state.yaw), Math.cos(state.yaw)];
      state.target[0] += speed * (-s * ahead + c * side);
      state.target[2] += speed * (-c * ahead - s * side);
    }
    // The patch follows (relocate.ts), the camera kept where it is in the world (in the tank's
    // coordinates it moves back as the tank moves on).
    const { dx, nx, nz } = solver.grid;
    const simDt = solver.simTime - lastSailTime;
    lastSailTime = solver.simTime;
    const move = mover.update([state.target[0] - (nx * dx) / 2, state.target[2] - (nz * dx) / 2], dt, simDt);
    if (move.shift) {
      const [sx, sz] = move.shift;
      solver.shiftWindow(sx, sz);
      state.target[0] -= sx * dx;
      state.target[2] -= sz * dx;
    }
    renderer.tankPresence = move.presence;
    camera.setState(state);
  }
  const mover = new TankMover({ dx: solver.grid.dx, cells: [solver.grid.nx, solver.grid.nz] });
  let lastSailTime = solver.simTime;

  window.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLSelectElement || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePlay();
    } else if (e.key === "s" || e.key === "S") startShake();
    else if (e.key === "d" || e.key === "D") dropRandom();
    else if (e.key === "r" || e.key === "R") resetView();
    else if (e.key === "c" || e.key === "C") setAutoCamera(!autoCamera);
    else if (e.key === "h" || e.key === "H") setPanel(panel.hidden);
    else if (e.key === "l" || e.key === "L") cycleLook();
    else if (e.key === "b" || e.key === "B") toggleBoat();
    else if (e.key === "[") stepSpeed(-1);
    else if (e.key === "]") stepSpeed(1);
  });

  // ---- Offline render (offline.ts) ------------------------------------------------------------
  /** Set once a render starts: the live simulation is gone and the frame loop idles. */
  let rendering = false;
  const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  const renderPanel = el<HTMLDivElement>("render");
  const renderDetail = el<HTMLSelectElement>("renderDetail");
  const renderEstimate = el<HTMLDivElement>("renderEstimate");
  const renderSpeed = el<HTMLSelectElement>("renderSpeed");
  el<HTMLButtonElement>("renderOpen").addEventListener("click", () => {
    renderPanel.hidden = !renderPanel.hidden;
    el<HTMLInputElement>("renderAuto").checked = autoCamera;
  });
  renderSpeed.value = String(playbackSpeed);
  for (const m of RENDER_DETAILS) {
    const res = Math.round(baseRes * m);
    renderDetail.add(new Option(`${m}× · ${res} cells/m`, String(res), m === DEFAULT_RENDER_DETAIL, m === DEFAULT_RENDER_DETAIL));
  }
  const renderSettings = (): RenderSettings => {
    const [width, height] = el<HTMLSelectElement>("renderSize").value.split("x").map(Number) as [number, number];
    return {
      width,
      height,
      supersample: el<HTMLInputElement>("renderSupersample").checked && 2 * width <= device.limits.maxTextureDimension2D ? 2 : 1,
      fps: Number(el<HTMLSelectElement>("renderFps").value),
      seconds: Math.max(0.1, Number(el<HTMLInputElement>("renderSeconds").value) || 5),
      speed: Number(renderSpeed.value),
      renderFactor: Number(el<HTMLSelectElement>("renderSurface").value),
      look: LOOKS[lookKey],
    };
  };
  /** Sizes and GPU memory for the chosen settings; disables Start past a hard WebGPU limit. */
  const updateEstimate = () => {
    const res = Number(renderDetail.value);
    const renderScene = SCENES[sceneKey].build(res);
    const grid = gridLayout(renderScene);
    const s = renderSettings();
    const band = simOptions(res).narrowBand ?? (grid.numCells >= NARROW_BAND_MIN_CELLS ? NARROW_BAND_DEFAULT : 0);
    // The solver sizes its particle buffers from the same estimate.
    const { full, band: seeded } = estimateParticles(renderScene, grid, band);
    const room = band > 0 ? Math.min(full, BAND_HEADROOM * seeded) : full;
    // Offline runs reserve no room for dropped water, nor surface-tension scratch unless on.
    const capacity = room;
    const perCell = MEMORY_PER_CELL - (solver.surfaceTension > 0 ? 0 : MEMORY_TENSION_PER_CELL);
    const dims = [grid.nx, grid.ny, grid.nz].map((n) => n * s.renderFactor);
    const voxels = dims[0]! * dims[1]! * dims[2]!;
    const texel = fieldTexelBytes(fieldFormat(device));
    // White water (when on): its ring (32 B a particle, 4 more in the spray list) and a foam
    // accumulator per voxel.
    const foam = simOptions(res).whitewater !== false;
    // The sun pass (sunlight.ts): its ray landings and floor textures.
    const sun = SunLight.bytes(sunLayout([grid.nx * grid.dx, grid.ny * grid.dx, grid.nz * grid.dx], grid.dx / s.renderFactor, LOOKS[lookKey].sun));
    const bytes =
      (perCell + ANISOTROPY_BYTES.perCell) * grid.numCells + (MEMORY_PER_PARTICLE + ANISOTROPY_BYTES.perParticle) * capacity + (MEMORY_PER_VOXEL + texel + (foam ? 4 : 0)) * voxels + (foam ? 36 * whitewaterCapacity(grid) : 0) + sun;
    const lim = device.limits;
    const gb = (n: number) => `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} GB`;
    // Hard limits: the browser refuses these outright (the surface texture's first clear needs
    // a staging buffer its own size, a texel a voxel -- the "DynamicUploaderStaging" error).
    const blocked =
      dims.some((d) => d > lim.maxTextureDimension3D)
        ? `the surface grid is ${dims.join("×")}, past this GPU's ${lim.maxTextureDimension3D} per side`
        : voxels * texel > lim.maxBufferSize
          ? `the surface grid needs ${gb(voxels * texel)} in one buffer, past this GPU's ${gb(lim.maxBufferSize)}`
          : Math.max(capacity * ANISOTROPY_BYTES.shapePerParticle, grid.numFaces * 8) > lim.maxStorageBufferBindingSize
            ? `the particle or velocity buffers pass this GPU's ${gb(lim.maxStorageBufferBindingSize)} per buffer`
            : null;
    const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : `${Math.round(n / 1e3)}k`);
    renderEstimate.innerHTML =
      `${grid.nx}×${grid.ny}×${grid.nz} grid (${fmt(grid.numCells)} cells) · ` +
      (band > 0 ? `~${fmt(seeded)} particles in the narrow band (of ${fmt(full)})` : `${fmt(full)} particles`) +
      `<br>${frameCount(s)} frames · surface grid ${fmt(voxels)} voxels · ~${gb(bytes)} of GPU memory` +
      (blocked
        ? `<br><span class="warn">Too big: ${blocked}. Lower the detail or the surface.</span>`
        : bytes > MEMORY_WARN
          ? `<br><span class="warn">More than most GPUs have (the browser can't tell how much this one has free); it may fail.</span>`
          : "");
    el<HTMLButtonElement>("renderStart").disabled = blocked !== null || rendering;
  };
  for (const id of ["renderDetail", "renderSurface", "renderSize", "renderSupersample", "renderSeconds", "renderSpeed", "renderFps"]) {
    el(id).addEventListener("input", updateEstimate);
  }
  updateEstimate();

  el<HTMLButtonElement>("renderStart").addEventListener("click", () => void startRender());
  el<HTMLButtonElement>("renderBack").addEventListener("click", restartWithQuery);
  async function startRender(): Promise<void> {
    const settings = renderSettings();
    const res = Number(renderDetail.value);
    rendering = true;
    for (const id of ["renderStart", "renderDetail", "renderSurface", "renderSize", "renderSupersample", "renderSeconds", "renderSpeed", "renderFps", "renderAuto"]) {
      (el(id) as HTMLButtonElement).disabled = true;
    }
    const stop = new AbortController();
    const stopButton = el<HTMLButtonElement>("renderStop");
    stopButton.hidden = false;
    stopButton.onclick = () => {
      stop.abort();
      stopButton.disabled = true;
    };
    el<HTMLButtonElement>("renderBack").hidden = false;
    // The live simulation's memory goes to the render's.
    solver.destroy();
    renderer.destroy();
    // The render draws into its own canvas, swapped in at its first frame: until then the
    // last live frame stays up.
    const preview = document.createElement("canvas");
    preview.style.objectFit = "contain";
    const buildStart = performance.now();
    const phase = (description: string) => {
      statusEl.textContent = `Building the ${res} cells/m simulation: ${description}… (${((performance.now() - buildStart) / 1000).toFixed(0)} s)`;
    };
    // The first GPU error stops the render: every frame after it would fail the same way
    // (and come out black).
    let gpuError: string | null = null;
    onGpuError = (message) => {
      gpuError ??= message.split("\n")[0]!.trim();
      stop.abort();
    };
    try {
      device.pushErrorScope("out-of-memory");
      device.pushErrorScope("validation");
      const sim = await buildSimulation(device, sceneKey, { ...simOptions(res), offline: true }, phase);
      const invalid = await device.popErrorScope();
      const oom = await device.popErrorScope();
      if (oom || invalid) throw new Error(`too big for this GPU (${(oom ?? invalid)!.message}). Pick a lower detail`);
      const g = sim.solver.grid;
      phase("Preparing the surface grid and the first frame");
      // The auto camera flies the render too, measuring the render's own simulation.
      const flight = el<HTMLInputElement>("renderAuto").checked ? { director: new Director(domain), probe: new InterestProbe(device, new PipelineCache(device), sim.solver) } : null;
      const moveCamera = flight
        ? async (seconds: number) => flight.director.update(camera, await flight.probe.measure(), seconds, settings.width / settings.height)
        : undefined;
      const blob = await renderVideo(device, sim.scene, sim.solver, camera, preview, settings, (p) => {
        if (gpuError) return;
        if (p.frame === 1) canvas.replaceWith(preview);
        const perFrame = p.elapsed / p.frame;
        const eta = perFrame * (p.frames - p.frame);
        const clock = (s: number) => (s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m` : s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${s.toFixed(0)}s`);
        statusEl.innerHTML =
          `Rendering ${g.nx}×${g.ny}×${g.nz} · ${sim.solver.numParticles.toLocaleString()} particles<br>` +
          `frame ${p.frame} / ${p.frames} · t = ${p.simTime.toFixed(2)} s · ${p.steps} steps · ${perFrame.toFixed(1)} s/frame · ` +
          `${clock(p.elapsed)} elapsed, ~${clock(eta)} left`;
      }, stop.signal, moveCamera);
      flight?.probe.destroy();
      sim.solver.destroy();
      if (gpuError) throw new Error(`the GPU reported "${gpuError}". Lower the detail or the surface`);
      showVideo(blob);
    } catch (err) {
      fail(`Render failed: ${(err as Error).message.replace(/\.+$/, "")}.`);
    } finally {
      stopButton.hidden = true;
    }
  }
  function showVideo(blob: Blob): void {
    const url = URL.createObjectURL(blob);
    const video = el<HTMLVideoElement>("renderVideo");
    video.src = url;
    video.hidden = false;
    const save = el<HTMLButtonElement>("renderSave");
    save.hidden = false;
    const name = `tide-${sceneKey}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.mp4`;
    save.onclick = async () => {
      // Published as a claude.ai artifact, the sandbox blocks page-started downloads: offer the
      // file through the viewer's `downloads` capability (it asks the viewer to confirm).
      const downloads = await artifactDownloads;
      if (downloads) {
        try {
          await downloads.save({ filename: name, data: blob });
        } catch (err) {
          const code = (err as { code?: string }).code;
          if (code !== "declined") fail(`Couldn't save the video (${code ?? (err as Error).message}).`);
        }
        return;
      }
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      a.click();
    };
    statusEl.innerHTML += `<br>Done: ${(blob.size / 1e6).toFixed(1)} MB. Save it before leaving the page.`;
  }

  (window as unknown as Record<string, unknown>).__tide = { device, scene, solver, renderer, camera, controls, profileOnce, dropAt, startShake, tick, kit, startRender };

  // ---- Frame loop -----------------------------------------------------------------------------
  const g = solver.grid;
  let frames = 0;
  let lastReport = performance.now();
  let lastFrameAt = performance.now();
  let lastStepsPerFrame = 0;
  let smoothedFrameTime = 1 / 60;
  let framesInFlight = 0;

  /** One frame of work; also exposed as __tide.tick for automation (headless browser
   * windows report hidden, which pauses requestAnimationFrame). */
  function tick(now: number = performance.now()): void {
    if (rendering) return;
    // (A bad timestamp -- automation calling tick() bare -- would make the camera NaN, and a
    // NaN view is saved into the URL.)
    const elapsed = (now - lastFrameAt) / 1000;
    const frameDt = Number.isFinite(elapsed) ? Math.min(Math.max(elapsed, 0), 0.1) : 1 / 60;
    // The GPU is still on earlier frames: skip this one (lastFrameAt stays, so the next frame
    // covers the time).
    const skipped = framesInFlight >= MAX_FRAMES_IN_FLIGHT;
    if (resolutionController) renderer.resolutionScale = resolutionController.update(now / 1000, skipped);
    if (skipped) return;
    lastFrameAt = now;
    smoothedFrameTime += FRAME_SMOOTHING * (frameDt - smoothedFrameTime);
    target.resize();
    if (autoCamera) {
      probe.poll();
      director.update(camera, probe.latest, frameDt, target.aspect);
    } else {
      controls.update(frameDt);
      persistView(now);
    }
    refreshHover();
    updateHand(frameDt);
    sail(frameDt);

    if (profiling && playing && now - lastProfileAt > 2000) {
      lastProfileAt = now;
      void profileOnce().then((timings) => {
        const total = timings.reduce((s, t) => s + t.microseconds, 0);
        console.log("[tide profile]", JSON.stringify(timings.map((t) => [t.label, Math.round(t.microseconds)])));
        profileText = `<br>GPU ms: ` + timings.map((t) => `${t.label} ${(t.microseconds / 1000).toFixed(2)}`).join(" · ") + ` · total ${(total / 1000).toFixed(1)}`;
      });
    }
    if (playing) {
      updateGravity();
      lastStepsPerFrame = solver.advanceFrame(Math.min(smoothedFrameTime, MAX_FRAME_TIME) * playbackSpeed, MAX_STEPS_PER_FRAME);
    }

    let highlight: Highlight | undefined;
    if (grab) highlight = { position: grab.position, radius: HAND_RADIUS, glow: 1 };
    else if (hover.hit?.kind === "liquid" && cursor.inside && cursor.buttons === 0 && hoverIsLiquidAt(cursor.x, cursor.y))
      highlight = { position: hover.hit.point, radius: HAND_RADIUS, glow: 0.45 };
    if (grab) canvas.style.cursor = "grabbing";
    else if (cursor.buttons === 0) canvas.style.cursor = highlight ? "pointer" : "grab";

    renderer.render(target.context, camera, target.aspect, highlight);
    framesInFlight++;
    void device.queue.onSubmittedWorkDone().then(() => framesInFlight--);
    frames++;

    if (now - lastReport > 500) {
      const fps = (frames * 1000) / (now - lastReport);
      const cfl = (solver.maxSpeed * solver.lastDt) / g.dx;
      const full = solver.numParticles >= solver.capacity ? " (full)" : "";
      statusEl.innerHTML =
        `${g.nx}×${g.ny}×${g.nz} grid · ${solver.numParticles.toLocaleString()} particles${full}<br>` +
        `t = ${solver.simTime.toFixed(2)} s${playbackSpeed === 1 ? "" : ` (${SPEED_LABELS[SPEEDS.indexOf(playbackSpeed)]} speed)`} · ${fps.toFixed(0)} fps<br>` +
        `<span class="dim">${lastStepsPerFrame} step(s)/frame · CFL ${cfl.toFixed(1)} · pressure ${solver.pressureIterationsUsed}/${solver.pressure.maxIterations} its${renderer.resolutionScale < 1 ? ` · drawn at ${Math.round(renderer.resolutionScale * 100)}%` : ""}</span>` +
        profileText;
      frames = 0;
      lastReport = now;
    }
  }
  function frame(now: number): void {
    tick(now);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((err) => {
  const statusEl = document.getElementById("status");
  if (statusEl) statusEl.innerHTML = `<span class="warn">${(err as Error).message}</span>`;
  console.error(err);
});
