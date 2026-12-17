// StoneLab Fire: the interactive app. Orbit with the mouse; tools act on the fire:
//   Torch   drag the fire's source through the air; its motion is imparted to the flame
//   Ignite  click to drop a fuel-rich fireball
//   Ball    drag a solid ball through the plume
//   Wind    drag to blow (horizontal drag direction and length set the wind)
import { HdrPost } from "@stonelab/render/post/post";
import { attachOrbitControls, capturePointer, configureCanvas, groupByLabel, requestComputeDevice, TimestampProfiler, type OrbitCamera } from "webgpu-compute-kit";
import { FireRenderer, type Look } from "@stonelab/render/fire/renderer";
import { burst, isSceneKey, SCENES, type Scene, type SceneKey } from "./scenes.js";
import { kindling, log } from "@stonelab/physics/fire/fuel";
import { oakFuel } from "@stonelab/physics/fire/tree";
import { captureFlipbook } from "@stonelab/render/fire/flipbook";
import { BUILT_IN_MESHES, builtInMesh, OBJECT_MODES, parseMeshFile, type Mesh, type ObjectMode, type SceneObject } from "@stonelab/physics/fire/objects";
import { encodePng } from "@stonelab/render/fire/png";
import { applyScene, cameraFor, createFireWorld, FireDirector, gridFor } from "./setup.js";
import { Scheduler } from "@stonelab/physics/stack/scheduler";
import type { FireParams, FireSolver } from "@stonelab/physics/fire/solver";

type Tool = "orbit" | "torch" | "ignite" | "ball" | "object" | "wind" | "logs" | "kindling" | "grass" | "tree" | "hose" | "bucket";
type V3 = [number, number, number];

const url = new URL(location.href);
/** Keep the scene and grid in the address bar where the host allows it (an embedded page
 * may not; then this is a no-op). */
const replaceUrl = () => {
  try {
    history.replaceState(null, "", url);
  } catch {
    // sandboxed host: no address bar to update
  }
};
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const statusEl = $("status");
const hintEl = $("hint");

function fail(message: string): void {
  const box = $("error");
  box.style.display = "grid";
  box.firstElementChild!.textContent = message;
  statusEl.textContent = "stopped";
}

/** Hands the viewer a file: through the claude.ai artifact viewer's downloads capability where
 * the page runs inside it (plain links do nothing there), else an ordinary download link. */
type Downloads = { save(r: { filename: string; data: Blob }): Promise<unknown> };
const host = (globalThis as { claude?: { use?: (name: string) => Promise<unknown> } }).claude;
const downloadsReady: Promise<Downloads | null> = host?.use ? (host.use("downloads") as Promise<Downloads | null>).catch(() => null) : Promise.resolve(null);
async function offerFile(filename: string, blob: Blob): Promise<void> {
  const downloads = await downloadsReady;
  if (downloads) {
    try { await downloads.save({ filename, data: blob }); } catch { /* declined or unavailable: nothing to do */ }
    return;
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

const HINTS: Record<Tool, string> = {
  orbit: "Drag to orbit · right-drag or shift-drag to pan · wheel to zoom · 1–5 pick a tool",
  torch: "Drag to move the fire's source through the air · fast moves fling the flame",
  ignite: "Click to drop a fireball · hold to keep feeding it",
  ball: "Drag the ball through the plume · the flame wraps and sheds around it",
  wind: "Drag horizontally to blow · the longer the drag, the stronger the wind",
  hose: "Hold to spray water where you point · hit the base of the fire to knock it down",
  bucket: "Click to throw a bucket of water at that spot",
  logs: "Click to drop a log, or drag to lay it along the drag · logs stack on logs",
  kindling: "Click or drag to scatter kindling: thin sticks that catch easily and burn hot",
  grass: "Drag to grow dry grass",
  object: "Drag an object through the fire (it pushes the gas as it moves) · shift-drag to turn it · add and import meshes in the panel",
  tree: "Click to plant an oak (a procedural tree, sized to the box) · live wood and leaves: hard to light",
};

async function main(): Promise<void> {
  let gpu;
  try {
    gpu = await requestComputeDevice({
      raiseLimits: ["maxStorageBufferBindingSize", "maxBufferSize", "maxStorageBuffersPerShaderStage", "maxComputeWorkgroupStorageSize"],
      onLost: (info) => fail(`The GPU device was lost (${info.message || info.reason}). Reload to restart.`),
      onUncapturedError: (e) => {
        console.error(e.message);
        statusEl.textContent = `GPU error: ${e.message.split("\n")[0]}`;
      },
    });
  } catch (e) {
    fail(`${(e as Error).message}\n\nStoneLab Fire needs WebGPU: a recent Chrome, Edge or Safari 26.`);
    return;
  }
  const { device } = gpu;
  const canvas = $<HTMLCanvasElement>("view");
  const target = configureCanvas(device, canvas, { maxDevicePixelRatio: 1.5 });
  const post = new HdrPost(device, target.format);

  const res = Number(url.searchParams.get("res") ?? (gpu.isLikelyLowMemory ? 64 : 96));
  let currentRes = res;
  const startScene = (isSceneKey(url.searchParams.get("scene") ?? "") ? url.searchParams.get("scene") : "campfire") as SceneKey;
  // the fire: a world (its box follows the fire) paced with the frame by the scheduler, its
  // renderer attached to whichever window is current
  const scheduler = new Scheduler(device);
  const fire = await createFireWorld(device, scheduler, res, (SCENES[startScene] as Scene).domain);
  const world = fire.world;
  let solver = world.solver, renderer = fire.renderer();
  world.onSwap = () => {
    solver = world.solver;
    renderer = fire.renderer();
    if (DEBUG_WINDOW && world.lastMove) {
      const m = world.lastMove;
      console.log(`[window] at ${(performance.now() / 1000).toFixed(2)} s ${m.dims.join("x")} check ${m.check.toFixed(0)} prewarm ${m.prewarm.toFixed(0)} build ${m.build.toFixed(0)} migrate ${m.migrate.toFixed(0)} ms`);
    }
  };
  const shaderErrors = await FireRenderer.checkShaders(device, solver.grid);
  if (shaderErrors.length) {
    fail(shaderErrors.join("\n"));
    return;
  }
  let camera = cameraFor(solver.grid.size);
  let controls = attachOrbitControls(canvas, camera, { claimPointer: (e) => claim(e) });
  // (for scripts: scripts/wildfire-look.mjs points the camera)
  (globalThis as { __crucible?: unknown }).__crucible = { camera: () => camera, solver: () => solver };

  const state = {
    scene: startScene,
    tool: "orbit" as Tool,
    paused: false,
    speed: 1,
    renderScale: Number(url.searchParams.get("scale") ?? 0.75),
    exposure: 1,
    autoExposure: true,
    temporal: 0.75,
    /** Rain (kg/s over the box); -1 = whatever the scene set. */
    rain: -1,
    hoseFlow: 2,
    /** The Logs tool lays green (wet, 50% moisture) wood instead of seasoned. */
    greenWood: false,
    /** The box follows the fire through an unbounded world (window.ts). */
    followFire: true,
    bloom: 0.05,
  };
  const director = new FireDirector();
  world.beforeStep = (s, dt) => director.update(s, dt);
  const DEBUG_WINDOW = url.searchParams.has("debugWindow");
  if (DEBUG_WINDOW) (globalThis as { __windowTimings?: boolean }).__windowTimings = true;

  const loadScene = (key: SceneKey) => {
    // a scene with a different box needs a new grid
    const want = gridFor(currentRes, (SCENES[key] as Scene).domain);
    world.reset();
    // (a window that has followed a fire elsewhere goes back to the scene's own box)
    if (want.dims.some((n, i) => n !== solver.grid.dims[i]) || Math.abs(want.height - solver.grid.size[1]) > 1e-6 || solver.origin[0] !== 0 || solver.origin[2] !== 0) {
      state.scene = key;
      void rebuild(currentRes);
      return;
    }
    state.scene = key;
    director.load(solver, applyScene(renderer, key));
    state.rain = -1;
    post.resetExposure();
    url.searchParams.set("scene", key);
    replaceUrl();
    buildPanel();
  };

  // ---- picking -------------------------------------------------------------------------
  const rayAt = (e: PointerEvent | MouseEvent) => {
    const r = canvas.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 2 - 1, y = 1 - ((e.clientY - r.top) / r.height) * 2;
    return camera.ray(x, y, r.width / r.height);
  };
  /** Where the ray meets the plane through `p` facing the camera. */
  const onViewPlane = (e: PointerEvent, p: V3): V3 => {
    const { origin: o, direction: d } = rayAt(e);
    const n = camera.basis().forward;
    const t = ((p[0] - o[0]) * n[0] + (p[1] - o[1]) * n[1] + (p[2] - o[2]) * n[2]) / (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
    return [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
  };
  /** Ground hit, else the vertical plane through the box centre. */
  const pickPoint = (e: PointerEvent): V3 => {
    const { origin: o, direction: d } = rayAt(e);
    const { lo, hi } = solver.bounds;
    if (d[1] < -1e-3) {
      const t = -o[1] / d[1], p: V3 = [o[0] + d[0] * t, 0, o[2] + d[2] * t];
      if (p[0] > lo[0] && p[0] < hi[0] && p[2] > lo[2] && p[2] < hi[2]) return p;
    }
    return onViewPlane(e, [(lo[0] + hi[0]) / 2, hi[1] * 0.3, (lo[2] + hi[2]) / 2]);
  };
  /** The middle of the window, at ground level (world m). */
  const windowCentre = (): V3 => { const { lo, hi } = solver.bounds; return [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2]; };
  const clampToBox = (p: V3, margin: number): V3 => {
    const { lo, hi } = solver.bounds;
    return [0, 1, 2].map((a) => Math.min(hi[a]! - margin, Math.max(lo[a]! + margin, p[a]!))) as V3;
  };

  /** A handheld nozzle just below and right of the camera, and the velocity that lands its
   * water on `target`: a hose-speed jet (faster for farther targets, ~30 m/s at most, like a
   * real straight stream) aimed by shooting -- the drops' flight is integrated with the same
   * drag and gravity water.ts gives them (in still air), and the aim raised by the miss. */
  const aimFrom = (target: V3, dropRadius: number, maxSpeed = 30): { position: V3; velocity: V3 } => {
    const { forward, right, up } = camera.basis();
    const eye = camera.eye;
    const position: V3 = [0, 1, 2].map((i) => eye[i]! + forward[i]! * 0.6 + right[i]! * 0.25 - up[i]! * 0.3) as V3;
    const d: V3 = [target[0] - position[0], target[1] - position[1], target[2] - position[2]];
    const dist = Math.hypot(d[0], d[1], d[2]) || 1;
    const reach = Math.hypot(d[0], d[2]);
    const speed = Math.min(maxSpeed, 8 + 0.8 * dist);
    const tau = Math.min(3, Math.max(0.02, (1000 * 4 * dropRadius * dropRadius) / (18 * 1.8e-5)));
    const h = 1 / 120;
    let aimY = target[1];
    let velocity: V3 = [0, 0, 0];
    for (let iter = 0; iter < 8; iter++) {
      const a: V3 = [d[0], aimY - position[1], d[2]];
      const n = Math.hypot(...a) || 1;
      velocity = [(a[0] / n) * speed, (a[1] / n) * speed, (a[2] / n) * speed];
      // fly until the drop has covered the horizontal distance (or falls well past it)
      let p: V3 = [0, 0, 0], v: V3 = [...velocity];
      let miss = 0;
      for (let t = 0; t < 6; t += h) {
        const k = 1 - Math.exp(-h / tau);
        v = [v[0] * (1 - k), v[1] * (1 - k) - 9.81 * h, v[2] * (1 - k)];
        const q: V3 = [p[0] + v[0] * h, p[1] + v[1] * h, p[2] + v[2] * h];
        const r0 = Math.hypot(p[0], p[2]), r1 = Math.hypot(q[0], q[2]);
        if (r1 >= reach) { const f = (reach - r0) / Math.max(r1 - r0, 1e-6); miss = p[1] + f * (q[1] - p[1]) - d[1]; break; }
        if (q[1] < -dist || r1 <= r0) { miss = q[1] - d[1]; break; }
        p = q;
      }
      if (Math.abs(miss) < 0.02) break;
      // (out of reach: the 45-degree lob is as far as it goes)
      aimY = Math.min(aimY - miss, position[1] + reach);
    }
    return { position, velocity };
  };
  let hoseTarget: V3 | null = null;
  const inside = (x: number, z: number, margin: number) => {
    const { lo, hi } = solver.bounds;
    return [Math.min(hi[0] - margin, Math.max(lo[0] + margin, x)), Math.min(hi[2] - margin, Math.max(lo[2] + margin, z))] as [number, number];
  };
  /** A log lands on the ground, or on the logs already there. */
  const dropLog = (at: [number, number], angle: number, length: number) => {
    const c = inside(at[0], at[1], length / 2 + 0.05);
    const r = 0.05 + 0.03 * Math.random();
    const under = solver.pieces.filter((p) => p.kind === "logs" && Math.hypot(p.center[0] - c[0], p.center[2] - c[1]) < (p.length + length) * 0.35).length;
    const y = r + Math.min(under, 4) * r * 1.6;
    const { deposit, piece } = log(c, angle, length, r, y, (Math.random() - 0.5) * 0.15, "logs", state.greenWood ? 0.5 : undefined);
    solver.addFuel([deposit], [piece]);
  };
  const dropKindling = (p: V3) => {
    const c = inside(p[0], p[2], 0.2);
    const sticks = kindling(c, 0.12, 8, Math.random);
    solver.addFuel(sticks.deposits, sticks.pieces);
  };
  /** The oak, as big as the box allows (a sapling in a small one). */
  const plantTree = (p: V3) => {
    const [W, H, D] = solver.grid.size;
    const scale = Math.min(0.3, (0.7 * H) / 14, (0.9 * Math.min(W, D)) / 24);
    const c = inside(p[0], p[2], 0.1);
    const green = state.greenWood;
    const t = oakFuel(solver.grid, { seed: 7, scale, base: c, foliageMoisture: green ? 1.0 : 0.75, woodMoisture: green ? 0.6 : 0.45 }, solver.origin);
    solver.addField(t.field, t.pieces, t.leaves);
  };
  const paintGrass = (p: V3) => {
    const c = inside(p[0], p[2], 0.1);
    solver.addFuel([{ kind: "grass", shape: "disc", center: [c[0], 0, c[1]], radius: 0.22, load: 0.3, patchiness: 0.3 }]);
  };
  /** The object the Object tool and the Objects panel act on. */
  let selected: SceneObject | null = null;
  let drag: { tool: Tool; last: V3; lastT: number; start?: { x: number; y: number }; pointer: number } | null = null;
  const claim = (e: PointerEvent): boolean => {
    const tool = e.button === 0 && !e.shiftKey ? state.tool : "orbit";
    if (tool === "orbit") return false;
    capturePointer(canvas, e.pointerId);
    if (tool === "torch") {
      // no flame to carry: light a hand torch in this scene (switching to the Torch scene would
      // need a new grid when the boxes differ)
      if (!director.base.length) {
        const s = solver.grid.size, c = windowCentre();
        director.base.push({ position: [c[0], Math.min(0.9, s[1] * 0.3), c[2]], radius: 0.13, fuel: 9, temperature: 1600, velocity: [0, 1.2, 0], flicker: 0.3 });
      }
      const src = director.base[0]!;
      drag = { tool, last: src.position.slice() as V3, lastT: performance.now(), pointer: e.pointerId };
    } else if (tool === "ball") {
      if (!solver.obstacle) {
        const s = solver.grid.size, c = windowCentre();
        solver.obstacle = { center: [c[0], s[1] * 0.55, c[2]], radius: s[0] * 0.14, velocity: [0, 0, 0] };
      }
      drag = { tool, last: solver.obstacle.center.slice() as V3, lastT: performance.now(), pointer: e.pointerId };
    } else if (tool === "object") {
      // the object nearest the pointer's ray (within its size), else the selected one
      const { origin: o, direction: d } = rayAt(e);
      let best: SceneObject | null = null, bestD = Infinity;
      for (const ob of solver.objects) {
        const r = [ob.position[0] - o[0], ob.position[1] - o[1], ob.position[2] - o[2]];
        const t = r[0]! * d[0] + r[1]! * d[1] + r[2]! * d[2];
        const dist = Math.hypot(r[0]! - d[0] * t, r[1]! - d[1] * t, r[2]! - d[2] * t);
        if (dist < ob.size * 0.7 && dist < bestD) { best = ob; bestD = dist; }
      }
      selected = best ?? selected;
      if (!selected || !solver.objects.includes(selected)) { hintEl.textContent = "No object here -- add one in the panel (Objects)"; return true; }
      if (selected.mode === "wood") { hintEl.textContent = "Wood is fuel in the volume: it burns where it lies (switch it to Solid to move it)"; return true; }
      drag = { tool, last: [...selected.position] as V3, lastT: performance.now(), pointer: e.pointerId, start: { x: e.clientX, y: e.clientY } };
      buildPanel();
    } else if (tool === "ignite") {
      const p = clampToBox(pickPoint(e), 0.3);
      p[1] = Math.max(p[1], 0.35);
      director.add(burst(p, 0.32), 0.18);
      solver.igniteGround = { x: p[0], z: p[2], radius: 0.3 };
      drag = { tool, last: p, lastT: performance.now(), pointer: e.pointerId };
    } else if (tool === "hose") {
      hoseTarget = pickPoint(e);
      drag = { tool, last: hoseTarget, lastT: performance.now(), pointer: e.pointerId };
    } else if (tool === "logs" || tool === "kindling" || tool === "grass") {
      const p = pickPoint(e);
      drag = { tool, last: p, lastT: performance.now(), pointer: e.pointerId, start: { x: p[0], y: p[2] } };
      if (tool === "kindling") dropKindling(p);
      if (tool === "grass") paintGrass(p);
    } else if (tool === "tree") {
      const p = pickPoint(e);
      hintEl.textContent = "Growing an oak…";
      // let the hint paint before the (seconds-long, first time) growth
      setTimeout(() => { plantTree(p); hintEl.textContent = HINTS.tree; }, 30);
      drag = { tool, last: p, lastT: performance.now(), pointer: e.pointerId };
    } else if (tool === "bucket") {
      const target = pickPoint(e);
      const { position, velocity } = aimFrom(target, 2e-3, 12);
      world.sim.spray.throwBall({ kind: "ball", position, velocity, spread: 0.16, flow: 8, dropRadius: 2e-3 });
      drag = { tool, last: target, lastT: performance.now(), pointer: e.pointerId };
    } else if (tool === "wind") {
      drag = { tool, last: [0, 0, 0], lastT: performance.now(), start: { x: e.clientX, y: e.clientY }, pointer: e.pointerId };
    }
    return true;
  };
  canvas.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.pointer) return;
    const now = performance.now(), dt = Math.max(1e-3, (now - drag.lastT) / 1000);
    if (drag.tool === "torch" || drag.tool === "ball") {
      const margin = drag.tool === "ball" ? (solver.obstacle?.radius ?? 0.2) + 0.05 : 0.15;
      const p = clampToBox(onViewPlane(e, drag.last), margin);
      const v: V3 = [(p[0] - drag.last[0]) / dt, (p[1] - drag.last[1]) / dt, (p[2] - drag.last[2]) / dt];
      const cap = (x: number) => Math.max(-6, Math.min(6, x));
      if (drag.tool === "torch") {
        const src = director.base[0];
        if (src) {
          src.position = p;
          src.velocity = [cap(v[0]) * 0.6, cap(v[1]) * 0.6 + (SCENES[state.scene].label === "Torch" ? 1.2 : 0), cap(v[2]) * 0.6];
        }
      } else if (solver.obstacle) {
        solver.obstacle.center = p;
        solver.obstacle.velocity = [cap(v[0]), cap(v[1]), cap(v[2])];
      }
      drag.last = p;
      drag.lastT = now;
    } else if (drag.tool === "object" && selected) {
      if (e.shiftKey && drag.start) {
        selected.rotation = [selected.rotation[0], selected.rotation[1] + (e.clientX - drag.start.x) * 0.01, selected.rotation[2] + (e.clientY - drag.start.y) * 0.01];
        drag.start = { x: e.clientX, y: e.clientY };
      } else {
        const p = clampToBox(onViewPlane(e, drag.last), selected.size * 0.4);
        selected.position = p;
        drag.last = p;
      }
      drag.lastT = now;
    } else if (drag.tool === "ignite") {
      const p = clampToBox(pickPoint(e), 0.3);
      p[1] = Math.max(p[1], 0.35);
      drag.last = p;
    } else if (drag.tool === "kindling" || drag.tool === "grass") {
      const p = pickPoint(e);
      if (Math.hypot(p[0] - drag.last[0], p[2] - drag.last[2]) > (drag.tool === "grass" ? 0.15 : 0.12)) {
        if (drag.tool === "kindling") dropKindling(p);
        else paintGrass(p);
        drag.last = p;
      }
    } else if (drag.tool === "logs") {
      drag.last = pickPoint(e);
    } else if (drag.tool === "hose") {
      hoseTarget = pickPoint(e);
    } else if (drag.tool === "wind" && drag.start) {
      // screen drag -> horizontal world direction, using the camera's right/forward
      const { right, forward } = camera.basis();
      const dx = (e.clientX - drag.start.x) / 120, dy = -(e.clientY - drag.start.y) / 120;
      const f = Math.hypot(forward[0], forward[2]) || 1;
      solver.params.wind = [right[0] * dx + (forward[0] / f) * dy, 0, right[2] * dx + (forward[2] / f) * dy];
      solver.params.windStrength = 0.8;
      syncPanel();
    }
  });
  const release = (e: PointerEvent) => {
    if (!drag || e.pointerId !== drag.pointer) return;
    if (drag.tool === "logs" && drag.start) {
      // a click drops a log at a random angle; a drag lays it along the drag
      const dxz = [drag.last[0] - drag.start.x, drag.last[2] - drag.start.y];
      const len = Math.hypot(dxz[0]!, dxz[1]!);
      dropLog([drag.start.x, drag.start.y], len > 0.15 ? Math.atan2(dxz[1]!, dxz[0]!) : Math.random() * Math.PI, len > 0.15 ? Math.min(Math.max(len, 0.4), 1.4) : 0.8);
    }
    if (drag.tool === "hose") hoseTarget = null;
    if (drag.tool === "ball" && solver.obstacle) solver.obstacle.velocity = [0, 0, 0];
    if (drag.tool === "torch" && director.base[0]) director.base[0].velocity = SCENES[state.scene].label === "Torch" ? [0, 1.2, 0] : undefined;
    drag = null;
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);

  // ---- UI --------------------------------------------------------------------------------
  const tools: [Tool, string][] = [["orbit", "Orbit"], ["torch", "Torch"], ["ignite", "Ignite"], ["ball", "Ball"], ["object", "Object"], ["wind", "Wind"], ["logs", "Logs"], ["kindling", "Kindling"], ["grass", "Grass"], ["tree", "Tree"], ["hose", "Hose"], ["bucket", "Bucket"]];
  const toolGroups: Record<string, Tool> = { Camera: "orbit", Fire: "torch", Fuel: "logs", Water: "hose" };
  const toolBar = $("tools");
  const setTool = (t: Tool) => {
    state.tool = t;
    for (const b of toolBar.querySelectorAll("button")) b.classList.toggle("on", b.dataset.tool === t);
    hintEl.textContent = HINTS[t];
    canvas.style.cursor = t === "orbit" ? "grab" : "crosshair";
  };
  // digits for the first ten, T for the tree
  const keyed = tools.map(([t]) => t).filter((t) => t !== "tree" && t !== "object");
  const keyOf = (t: Tool) => (t === "tree" ? "T" : t === "object" ? "O" : String((keyed.indexOf(t) + 1) % 10));
  tools.forEach(([t, label]) => {
    const group = Object.entries(toolGroups).find(([, first]) => first === t);
    if (group) {
      const h = document.createElement("div");
      h.className = "group";
      h.textContent = group[0];
      toolBar.append(h);
    }
    const b = document.createElement("button");
    b.dataset.tool = t;
    b.innerHTML = `${label}<kbd>${keyOf(t)}</kbd>`;
    b.onclick = () => setTool(t);
    toolBar.append(b);
  });

  const panel = $("panel");
  const syncers: (() => void)[] = [];
  const syncPanel = () => syncers.forEach((s) => s());
  function slider<T extends object>(parent: HTMLElement, obj: () => T, key: keyof T & string, label: string, min: number, max: number, step: number, onChange?: () => void): void {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<label title="${label}">${label}</label><input type="range" min="${min}" max="${max}" step="${step}"><output></output>`;
    const input = row.querySelector("input")!, out = row.querySelector("output")!;
    const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
    const sync = () => {
      const v = obj()[key] as unknown as number;
      input.value = String(v);
      out.textContent = fmt(v);
    };
    input.oninput = () => {
      (obj() as Record<string, unknown>)[key] = Number(input.value);
      out.textContent = fmt(Number(input.value));
      onChange?.();
    };
    syncers.push(sync);
    sync();
    parent.append(row);
  }
  const section = (title: string) => {
    const h = document.createElement("h2");
    h.textContent = title;
    panel.append(h);
  };
  function buildPanel(): void {
    panel.replaceChildren();
    syncers.length = 0;
    section("Scenes");
    const grid = document.createElement("div");
    grid.className = "scenes";
    for (const [key, sc] of Object.entries(SCENES)) {
      const b = document.createElement("button");
      b.textContent = sc.label;
      b.classList.toggle("on", key === state.scene);
      b.onclick = () => loadScene(key as SceneKey);
      grid.append(b);
    }
    panel.append(grid);
    const desc = document.createElement("p");
    desc.id = "desc";
    desc.textContent = SCENES[state.scene].description;
    panel.append(desc);

    const actions = document.createElement("div");
    actions.className = "actions";
    const btn = (label: string, fn: () => void) => {
      const b = document.createElement("button");
      b.textContent = label;
      b.onclick = fn;
      actions.append(b);
      return b;
    };
    const pause = btn(state.paused ? "Play" : "Pause", () => {
      state.paused = !state.paused;
      pause.textContent = state.paused ? "Play" : "Pause";
    });
    btn("Reset", () => loadScene(state.scene));
    btn("Camera", () => controls.reset());
    // a game flipbook from here on: 8 x 8 frames at 15 fps, premultiplied RGBA, this camera
    const fbBtn = btn("Export flipbook", async () => {
      if (fbBtn.disabled) return;
      const wasPaused = state.paused;
      state.paused = true;
      fbBtn.disabled = true;
      try {
        const fb = await captureFlipbook(device, renderer, (s, dt) => director.update(s, dt), {
          cols: 8, rows: 8, tile: 256, interval: 1 / 15, viewProj: camera.viewProj(1), eye: camera.eye,
          onProgress: (f, n) => { fbBtn.textContent = `Capturing ${f}/${n}`; },
        });
        await offerFile(`crucible-${state.scene}-flipbook-8x8.png`, await encodePng(fb.rgba, fb.width, fb.height));
      } finally {
        fbBtn.textContent = "Export flipbook";
        fbBtn.disabled = false;
        state.paused = wasPaused;
      }
    });
    fbBtn.title = "8 x 8 frames, 15 fps, 256 px tiles, premultiplied alpha (blend: one, one-minus-src-alpha), from the current camera";
    btn("Hide panel (H)", () => panel.classList.add("hidden"));
    panel.append(actions);

    const P = () => solver.params as FireParams, L = () => renderer.look as Look, S = () => state;
    section("Combustion");
    slider(panel, P, "heatRelease", "Heat release", 400, 3000, 10);
    slider(panel, P, "ignition", "Ignition (K)", 400, 1200, 10);
    slider(panel, P, "sootYield", "Soot yield", 0, 3, 0.02);
    slider(panel, P, "sootAbsorption", "Soot radiation", 0, 3, 0.02);
    slider(panel, P, "smagorinsky", "Subgrid mixing", 0, 0.4, 0.01);
    slider(panel, P, "bedDrag", "Pile drag", 0, 20, 0.1);
    slider(panel, P, "cooling", "Extra cooling", 0, 3, 0.02);
    section("Motion");
    slider(panel, P, "buoyancy", "Buoyancy", 0, 1.5, 0.01);
    slider(panel, P, "vorticity", "Vorticity", 0, 20, 0.1);
    slider(panel, P, "turbulence", "Turbulence", 0, 20, 0.1);
    slider(panel, P, "turbulenceScale", "Turb. scale", 0.5, 8, 0.05);
    slider(panel, P, "disturbance", "Disturbance", 0, 60, 1);
    slider(panel, P, "disturbanceScale", "Disturbance block (m)", 0.02, 0.5, 0.01);
    slider(panel, P, "shredding", "Shredding", 0, 40, 1);
    slider(panel, P, "smokeDecay", "Smoke decay", 0, 1, 0.005);
    slider(panel, () => solver.params.wind, 0 as never, "Wind x", -4, 4, 0.05);
    slider(panel, () => solver.params.wind, 2 as never, "Wind z", -4, 4, 0.05);
    slider(panel, S, "speed", "Time scale", 0.1, 2, 0.05);
    section("Look");
    slider(panel, L, "intensity", "Intensity", 0.2, 12, 0.05);
    slider(panel, L, "whitePoint", "White point", 1200, 6500, 50);
    slider(panel, L, "gamma", "Range", 0.2, 1, 0.01);
    slider(panel, L, "smokeDensity", "Smoke density", 0, 8, 0.05);
    slider(panel, L, "smokeAlbedo", "Smoke albedo", 0, 1, 0.01);
    slider(panel, L, "multiScatter", "Multiple scattering", 0, 1.5, 0.05);
    slider(panel, L, "skyOcclusion", "Sky occlusion", 0, 1, 0.05);
    slider(panel, L, "blueCore", "Blue core", 0, 4, 0.05);
    slider(panel, L, "glow", "Fire light", 0, 2, 0.01);
    slider(panel, L, "haze", "Heat haze", 0, 4, 0.05);
    slider(panel, L, "sunIntensity", "Sun", 0, 3, 0.05);
    slider(panel, S, "exposure", "Exposure", 0.1, 4, 0.01);
    const autoRow = document.createElement("div");
    autoRow.className = "row";
    autoRow.innerHTML = `<label>Auto exposure</label><input type="checkbox"><output></output>`;
    const autoBox = autoRow.querySelector("input")!;
    autoBox.checked = state.autoExposure;
    autoBox.onchange = () => {
      state.autoExposure = autoBox.checked;
      post.resetExposure();
    };
    panel.append(autoRow);
    slider(panel, S, "bloom", "Bloom", 0, 0.3, 0.005);
    const skyRow = document.createElement("div");
    skyRow.className = "row";
    skyRow.innerHTML = `<label>Sky</label><select><option>night</option><option>dusk</option><option>day</option></select><output></output>`;
    const sky = skyRow.querySelector("select")!;
    sky.value = renderer.look.sky;
    sky.onchange = () => (renderer.look.sky = sky.value as Look["sky"]);
    panel.append(skyRow);
    section("Objects");
    {
      // meshes in the fire: built-in shapes or your own (OBJ, STL, GLB)
      const row = document.createElement("div");
      row.className = "actions";
      const place = (name: string, mesh: Mesh) => {
        const s = solver.grid.size, c = windowCentre();
        const size = Math.min(1.2, 0.35 * Math.min(s[0], s[1], s[2]));
        const ob: SceneObject = { name, mesh, position: [c[0], Math.min(s[1] * 0.45, size * 0.5 + 0.6), c[2]], rotation: [0, 0, 0], size, mode: "solid" };
        try { solver.addObject(ob); } catch (err) { hintEl.textContent = String((err as Error).message); return; }
        selected = ob;
        setTool("object");
        buildPanel();
      };
      for (const name of Object.keys(BUILT_IN_MESHES)) {
        const b = document.createElement("button");
        b.textContent = name;
        b.onclick = () => place(name, builtInMesh(name));
        row.append(b);
      }
      const imp = document.createElement("button");
      imp.textContent = "Import mesh…";
      const file = document.createElement("input");
      file.type = "file";
      file.accept = ".obj,.stl,.glb";
      file.onchange = async () => {
        const f = file.files?.[0];
        if (!f) return;
        try {
          const mesh = parseMeshFile(f.name, await f.arrayBuffer());
          if (!mesh.indices.length) throw new Error("no triangles found");
          place(f.name.replace(/\.[^.]+$/, ""), mesh);
        } catch (err) {
          hintEl.textContent = `Couldn't read ${f.name}: ${(err as Error).message}`;
        }
        file.value = "";
      };
      imp.onclick = () => file.click();
      file.style.display = "none";
      row.append(imp, file);
      panel.append(row);
      if (selected && solver.objects.includes(selected)) {
        const ob = selected;
        const modeRow = document.createElement("div");
        modeRow.className = "row";
        modeRow.innerHTML = `<label>${ob.name}</label><select>${OBJECT_MODES.map((m) => `<option value="${m}">${m === "solid" ? "Solid (collider)" : m === "burning" ? "Burning surface" : "Wood (fuel)"}</option>`).join("")}</select><output></output>`;
        const sel = modeRow.querySelector("select")!;
        sel.value = ob.mode;
        sel.onchange = () => { solver.setObjectMode(ob, sel.value as ObjectMode); };
        panel.append(modeRow);
        slider(panel, () => ob as unknown as Record<string, number>, "size", "Size (m)", 0.1, Math.max(...solver.grid.size) * 0.8, 0.01);
        const del = document.createElement("div");
        del.className = "actions";
        const rm = document.createElement("button");
        rm.textContent = "Remove object";
        rm.onclick = () => { solver.removeObject(ob); selected = null; buildPanel(); };
        del.append(rm);
        panel.append(del);
      }
    }
    section("Quality");
    {
      const row = document.createElement("div");
      row.className = "row";
      row.innerHTML = `<label title="The box is a window onto an unbounded world: it grows, moves and shrinks with the fire; burnt ground beyond it is remembered">Follow the fire</label><input type="checkbox"><output></output>`;
      const box = row.querySelector("input")!;
      box.checked = state.followFire;
      box.onchange = () => (state.followFire = box.checked);
      panel.append(row);
    }
    const resRow = document.createElement("div");
    resRow.className = "row";
    resRow.innerHTML = `<label>Grid</label><select>${[48, 64, 80, 96, 128, 160, 192, 224].map((r) => `<option value="${r}">${r}×${Math.round(r * 1.5)}×${r}</option>`).join("")}</select><output></output>`;
    const resSel = resRow.querySelector("select")!;
    resSel.value = String(currentRes);
    resSel.onchange = () => {
      url.searchParams.set("res", resSel.value);
      replaceUrl();
      void rebuild(Number(resSel.value));
    };
    panel.append(resRow);
    slider(panel, S, "renderScale", "Render scale", 0.3, 1, 0.05);
    slider(panel, L, "step", "March step", 0.4, 2, 0.05);
    slider(panel, S, "temporal", "Temporal AA", 0, 0.95, 0.01);
    section("Fuel");
    const greenRow = document.createElement("div");
    greenRow.className = "row";
    greenRow.innerHTML = `<label>Green logs</label><input type="checkbox"><output></output>`;
    const greenBox = greenRow.querySelector("input")!;
    greenBox.checked = state.greenWood;
    greenBox.onchange = () => (state.greenWood = greenBox.checked);
    panel.append(greenRow);
    slider(panel, P, "pyrolysisRate", "Burn speed", 0.2, 3, 0.05);
    section("Water");
    const W = () => state;
    if (state.rain < 0) state.rain = world.sim.spray.sources.filter((w) => w.kind === "rain").reduce((a, w) => a + w.flow, 0);
    slider(panel, W, "rain", "Rain (kg/s)", 0, 2, 0.01);
    slider(panel, W, "hoseFlow", "Hose (kg/s)", 0.2, 6, 0.1);
    slider(panel, P, "wetQuench", "Soak (kg/m²)", 0.05, 3, 0.05);
    slider(panel, L, "humidity", "Humidity", 0, 1, 0.01);
    slider(panel, L, "mist", "Mist density", 0, 400, 1);
    section("Sparks");
    const Sp = () => world.sim.sparks.settings;
    slider(panel, Sp, "rate", "Trickle", 0, 6, 0.05);
    slider(panel, Sp, "pops", "Pops / s", 0, 4, 0.05);
    slider(panel, Sp, "popSize", "Pop size", 1, 60, 1);
    slider(panel, Sp, "temperature", "Heat (K)", 900, 2200, 10);
    slider(panel, Sp, "streak", "Streak", 0, 2, 0.05);
    slider(panel, Sp, "brightness", "Brightness", 0, 40, 0.5);
    slider(panel, Sp, "cooling", "Lifetime", 0.2, 4, 0.05);
    slider(panel, Sp, "drag", "Drag time", 0.02, 1, 0.01);
    slider(panel, Sp, "weight", "Weight", -0.2, 1, 0.01);
    slider(panel, Sp, "size", "Size", 0.5, 5, 0.05);
  }

  async function rebuild(r: number): Promise<void> {
    currentRes = r;
    // (a window move in flight is thrown away; the new box starts at a step boundary)
    await world.rebuild({ ...gridFor(r, (SCENES[state.scene] as Scene).domain), baseCells: r ** 3 * 1.5 });
    const cam = camera.state();
    controls.dispose();
    const fresh = cameraFor(solver.grid.size) as OrbitCamera;
    // keep the viewer's angle, but frame the new box
    camera = fresh;
    camera.yaw = cam.yaw;
    camera.pitch = cam.pitch;
    controls = attachOrbitControls(canvas, camera, { claimPointer: (e) => claim(e) });
    loadScene(state.scene);
  }

  window.addEventListener("keydown", (e) => {
    if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "SELECT") return;
    const keyedTools = tools.filter(([t]) => t !== "tree" && t !== "object");
    const i = e.key === "0" ? 9 : Number(e.key) - 1;
    if (e.key === "t" || e.key === "T") setTool("tree");
    else if (e.key === "o" || e.key === "O") setTool("object");
    else if (i >= 0 && i < keyedTools.length) setTool(keyedTools[i]![0]);
    else if (e.key === " ") {
      state.paused = !state.paused;
      buildPanel();
      e.preventDefault();
    } else if (e.key === "r" || e.key === "R") loadScene(state.scene);
    else if (e.key === "h" || e.key === "H") panel.classList.toggle("hidden");
  });

  setTool("orbit");
  loadScene(state.scene);

  // ---- frame loop ------------------------------------------------------------------------
  let last = performance.now();
  let lastCam: ReturnType<OrbitCamera["state"]> | null = null;
  let frames = 0, fpsTime = last, fps = 0, frameIndex = 0;
  world.keep = () => {
    const keep = [...director.base, ...director.bursts.map((b) => b.emitter)].map((e) => {
      const r = e.halfExtents ? Math.max(...e.halfExtents) : e.radius;
      return { lo: e.position.map((x) => x - r) as V3, hi: e.position.map((x) => x + r) as V3 };
    });
    if (selected && solver.objects.includes(selected)) keep.push({ lo: selected.position.map((x) => x - selected!.size / 2) as V3, hi: selected.position.map((x) => x + selected!.size / 2) as V3 });
    return keep;
  };
  const frame = () => {
    const now = performance.now();
    const wall = Math.min(0.05, (now - last) / 1000);
    last = now;
    controls.update(wall);
    target.resize();
    const w = Math.max(16, Math.round(canvas.width * state.renderScale)), h = Math.max(16, Math.round(canvas.height * state.renderScale));
    post.resize(w, h);

    // bursts age out; an ignite drag keeps feeding a fresh one where the pointer is
    if (drag?.tool === "ignite" && frameIndex % 6 === 0) director.add(burst(drag.last, 0.24), 0.12);
    // the hose runs while held; rain is a standing source sized by its slider
    const water = world.sim.spray.sources;
    for (let i = water.length - 1; i >= 0; i--) if (water[i]!.kind === "nozzle" || (water[i]!.kind === "rain" && state.rain >= 0)) water.splice(i, 1);
    if (hoseTarget) {
      const { position, velocity } = aimFrom(hoseTarget, 8e-4);
      water.push({ kind: "nozzle", position, velocity, spread: 0.025, flow: state.hoseFlow, dropRadius: 8e-4 });
    }
    if (state.rain > 0) {
      const size = solver.grid.size, c = windowCentre();
      water.push({ kind: "rain", position: [c[0], size[1] * 0.98, c[2]], velocity: [0, 0, 0], spread: size[0] * 0.5, flow: state.rain, dropRadius: 1.2e-3 });
    }
    // as much simulation as real time asks and the frame affords (stack/scheduler.ts); the
    // speed slider scales the step
    const entry = world.entry;
    entry.paused = state.paused;
    entry.speed = state.speed;
    entry.options.dt = (1 / 60) * state.speed;
    const enc = device.createCommandEncoder();
    scheduler.frame(enc, wall);
    const statsNow = frameIndex % 30 === 0 && solver.encodeStats(enc);
    renderer.encode(enc, post.hdrView, w, h, camera.viewProj(target.aspect), camera.eye, solver.time);
    // temporal accumulation only while the camera holds still (there is no reprojection)
    const cam = camera.state();
    const moved = !lastCam || Math.abs(cam.yaw - lastCam.yaw) + Math.abs(cam.pitch - lastCam.pitch) + Math.abs(cam.distance - lastCam.distance) / cam.distance + Math.hypot(cam.target[0] - lastCam.target[0], cam.target[1] - lastCam.target[1], cam.target[2] - lastCam.target[2]) > 1e-4;
    lastCam = cam;
    post.encode(enc, target.context.getCurrentTexture().createView(), {
      exposure: state.exposure,
      autoExposure: state.autoExposure,
      dt: wall,
      temporal: moved ? 0 : state.temporal,
      bloom: state.bloom,
      bloomRadius: 1,
    });
    scheduler.endFrame(enc);
    device.queue.submit([enc.finish()]);
    scheduler.afterSubmit();
    if (statsNow) void solver.readStats();
    // (the window moves between steps, never inside one)
    world.follow = state.followFire;
    world.update();
    // a moving ball keeps its velocity only while it is dragged and moving
    if (solver.obstacle && drag?.tool !== "ball") solver.obstacle.velocity = [0, 0, 0];

    frames++;
    frameIndex++;
    if (now - fpsTime > 500) {
      fps = (frames * 1000) / (now - fpsTime);
      frames = 0;
      fpsTime = now;
      const [nx, ny, nz] = solver.grid.dims;
      statusEl.textContent = `${fps.toFixed(0)} fps · ${nx}×${ny}×${nz} (${(solver.grid.cells / 1e6).toFixed(2)}M cells${solver.sparse ? `, ${(100 * solver.activeFraction).toFixed(0)}% active` : ""}) · pressure ${solver.lastIterations.toFixed(0)} it · ${state.paused ? "paused" : `t ${solver.time.toFixed(1)} s`}${!state.paused && world.entry.rate < 0.95 ? ` · sim ${world.entry.rate.toFixed(2)}× (GPU-bound)` : ""}`;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  // (for scripts: GPU time of one step and one render, per pass; needs timestamp-query)
  Object.assign(globalThis as unknown as { __crucible: object }, {
    __crucible: {
      camera: () => camera,
      solver: () => solver,
      pacer: () => ({ sliceMs: [...world.entry.sliceMs], otherMs: scheduler.otherMs, rate: world.entry.rate }),
      profile: async () => {
        if (!device.features.has("timestamp-query") || world.entry.cursor !== 0) return null;
        const prof = new TimestampProfiler(device, 128);
        const enc = device.createCommandEncoder();
        solver.step(enc, (1 / 60) * state.speed, prof);
        const w = Math.max(16, Math.round(canvas.width * state.renderScale)), h = Math.max(16, Math.round(canvas.height * state.renderScale));
        renderer.encode(enc, post.hdrView, w, h, camera.viewProj(target.aspect), camera.eye, solver.time, prof);
        prof.resolve(enc);
        device.queue.submit([enc.finish()]);
        const rows = groupByLabel(await prof.readResults());
        prof.destroy();
        return rows.map((r) => [r.label, r.totalMicroseconds / 1000]);
      },
    },
  });
  Object.assign(window, { fire: { get solver(): FireSolver { return solver; }, get renderer() { return renderer; }, state, loadScene, setTool } });
}

void main().catch((e) => fail(String((e as Error).stack ?? e)));
