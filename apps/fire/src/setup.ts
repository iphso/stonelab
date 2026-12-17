// Construction shared by the app and the offline scripts.
import { OrbitCamera } from "webgpu-compute-kit";
import { FireRenderer, DEFAULT_LOOK } from "@stonelab/render/fire/renderer";
import { DEFAULT_PARAMS, type Emitter, type FireSolver, type FireSolverOptions } from "@stonelab/physics/fire/solver";
import { DEFAULT_SPARKS } from "@stonelab/physics/fire/sparks";
import { FireSim } from "@stonelab/physics/fire/sim";
import { FireWorld, gridFor as gridForDomain } from "@stonelab/physics/fire/world";
import { SurfaceMap } from "@stonelab/physics/stack/surface";
import type { Scheduler } from "@stonelab/physics/stack/scheduler";
import { SCENES, type Scene, type SceneKey } from "./scenes.js";
import { layFuel } from "@stonelab/physics/fire/recipes";

/** The default box (m); the grid is res x 1.5 res x res over it. */
export const DEFAULT_DOMAIN: [number, number, number] = [2, 3, 2];

/** A box of `domain` metres with the cell budget of a res x 1.5 res x res grid (physics fire/world.ts). */
export function gridFor(res: number, domain: readonly [number, number, number] = DEFAULT_DOMAIN): { dims: [number, number, number]; height: number } {
  return gridForDomain(res, domain);
}

/** The app's fire: a FireWorld (window following the fire) at quality `res` over `domain`, with a
 * FireRenderer attached to whichever window is current. */
export async function createFireWorld(device: GPUDevice, scheduler: Scheduler, res: number, domain?: readonly [number, number, number], options: Partial<Omit<FireSolverOptions, "surface">> = {}): Promise<{ world: FireWorld; renderer: () => FireRenderer }> {
  const world = await FireWorld.create(device, { scheduler, ...gridFor(res, domain), ...options, baseCells: res ** 3 * 1.5 });
  const renderer = world.attach<FireRenderer>((d, sim, prev) => new FireRenderer(d, sim, prev));
  return { world, renderer };
}

/** A fire without a world (offline scripts): one FireSim and its renderer. */
export async function createFire(device: GPUDevice, res: number, domain?: readonly [number, number, number], options: Partial<FireSolverOptions> = {}): Promise<{ sim: FireSim; solver: FireSolver; renderer: FireRenderer }> {
  const sim = await FireSim.create(device, { ...gridFor(res, domain), ...options, surface: new SurfaceMap(device) });
  return { sim, solver: sim.solver, renderer: new FireRenderer(device, sim) };
}

export function applyScene(renderer: FireRenderer, key: SceneKey): Scene {
  const sim = renderer.sim, solver = sim.solver;
  const scene: Scene = SCENES[key];
  Object.assign(solver.params, structuredClone(DEFAULT_PARAMS), structuredClone(scene.params ?? {}));
  Object.assign(renderer.look, structuredClone(DEFAULT_LOOK), structuredClone(scene.look ?? {}));
  const size = solver.grid.size;
  solver.emitters.length = 0;
  solver.emitters.push(...scene.emitters(size));
  // (objects and the obstacle first: laying the fuel resets the solver, which places them)
  solver.sceneObjects = scene.objects?.(size) ?? [];
  solver.obstacle = scene.obstacle ? { center: [size[0] / 2, size[1] * 0.55, size[2] / 2], radius: size[0] * 0.14, velocity: [0, 0, 0] } : null;
  layFuel(solver, scene.fuel?.(size) ?? {});
  Object.assign(sim.sparks.settings, DEFAULT_SPARKS, scene.sparks ?? {});
  sim.sparks.reset();
  sim.spray.reset();
  sim.spray.sources.length = 0;
  sim.spray.sources.push(...(scene.water?.(size) ?? []));
  return scene;
}

export function cameraFor(size: [number, number, number]): OrbitCamera {
  return new OrbitCamera({
    target: [size[0] / 2, size[1] * 0.42, size[2] / 2],
    yaw: 0.55,
    pitch: 0.12,
    distance: 1.55 * Math.max(size[1], 0.75 * Math.max(size[0], size[2])),
    fovY: (40 * Math.PI) / 180,
    near: 0.05,
    far: 200,
    minDistance: 0.5,
    maxDistance: 40,
    minPitch: -0.05,
    maxPitch: 1.45,
  });
}

/**
 * Which emitters are live each step: the scene's own (which tools may move), timed bursts from
 * the scene, and one-shot bursts the user adds; bursts age out. Shared by the app and the
 * offline scripts so a scene plays the same in both.
 */
export class FireDirector {
  base: Emitter[] = [];
  bursts: { emitter: Emitter; life: number }[] = [];
  private scene: Scene | null = null;
  private clock = 0;
  private nextBurst = Infinity;
  /** Lobes of a scene burst that start later (`delay`), by the clock they start at. */
  private pending: { at: number; emitter: Emitter; life: number }[] = [];

  load(solver: FireSolver, scene: Scene): void {
    this.scene = scene;
    this.base = solver.emitters.slice();
    this.bursts = [];
    this.pending = [];
    this.clock = 0;
    this.nextBurst = scene.bursts ? (scene.bursts.first ?? 0) : Infinity;
    if (solver.starter) this.bursts.push({ emitter: { ...solver.starter.emitter }, life: solver.starter.life });
  }

  add(emitter: Emitter, life: number): void {
    this.bursts.push({ emitter, life });
  }

  /** Advance by dt (simulated seconds) and set the solver's emitters for the next step. */
  update(solver: FireSolver, dt: number): void {
    this.clock += dt;
    const sb = this.scene?.bursts;
    if (sb && this.clock >= this.nextBurst) {
      const made = sb.make(this.scene?.domain ?? DEFAULT_DOMAIN);
      for (const b of Array.isArray(made) ? made : [made]) {
        if (b.delay) this.pending.push({ at: this.clock + b.delay, emitter: b.emitter, life: b.life });
        else this.bursts.push({ emitter: b.emitter, life: b.life });
      }
      this.nextBurst += sb.every;
    }
    if (this.pending.length) {
      for (const b of this.pending) if (this.clock >= b.at) this.bursts.push({ emitter: b.emitter, life: b.life });
      this.pending = this.pending.filter((b) => this.clock < b.at);
    }
    this.bursts = this.bursts.filter((b) => (b.life -= dt) > 0);
    solver.emitters.length = 0;
    solver.emitters.push(...this.base, ...this.bursts.map((b) => b.emitter));
  }
}
