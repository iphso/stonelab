// Solid bodies supplied from outside the core solver: the extension point for a module that adds its own
// geometry (an electrode shape, a baffle, a nozzle holder) without the core knowing about it.
//
// A body kind is registered once under a name (`registerBodyKind`), and a run's config lists instances by
// that name (`geometry.bodies: [{ kind, ...params }]`), so config.json stays complete and reproducible.
// The core then uses every body as
//   - a flow obstacle: its signed distance enters the host SDF (`makeSdf`, masks and cut links) and the
//     WGSL SDF the flow kernels evaluate (`sdfWgsl`), so the two must describe the same surface;
//   - under `ehd`, a corona electrode at the emitter potential (a body is an emitter only if its kind
//     provides `emitter`, which builds the sub-grid emitter on the solved electrostatic system).
//
// The kind's module has to be imported before a run that names it is built: in the Node runner pass
// `--plugin=<module>` (scripts/solver3d-run.ts; stonelab.solver3d.run_solver3d(plugins=[...])).

import type { requestComputeDevice } from "webgpu-compute-kit";
import type { EhdConfig } from "./config.js";
import type { Electrode, ElectroSystem } from "./electrostatics.js";
import type { GridGeom } from "./geometry.js";
import type { EmitterSpec } from "./ions.js";

type Device = Awaited<ReturnType<typeof requestComputeDevice>>["device"];

/** One body in a run's config: the registered kind and its own parameters (JSON). */
export interface BodyConfig {
  kind: string;
  [param: string]: unknown;
}

/** Where a body sits: the period of z (m; 0 = not periodic) and its index in geometry.bodies. */
export interface BodyContext {
  lz: number;
  index: number;
}

/** A built body. */
export interface Body {
  /** The body as an electrode at `potential` (its `sdf`, m, negative inside, is also the flow obstacle). */
  electrode(potential: number, name: string): Electrode;
  /** WGSL for the same surface: helper declarations (module scope; names must be unique per body, e.g.
   * suffixed with the index) and a function name `fn <name>(p: vec3f) -> f32` (metres, negative inside,
   * periodic images handled inside). */
  wgsl: { decls: string; fn: string };
}

export interface BodyEmitterContext {
  device: Device;
  sys: ElectroSystem;
  /** This body's index in sys.electrodes. */
  electrode: number;
  grid: GridGeom;
  ehd: EhdConfig;
  /** The kind's options for this run (ehd.bodyEmitters). */
  options: Record<string, unknown>;
}

export interface BodyKind {
  build(cfg: BodyConfig, ctx: BodyContext): Body;
  /** The body's sub-grid corona emitter (async: it may run nested electrostatic solves). */
  emitter?(cfg: BodyConfig, ctx: BodyEmitterContext): Promise<EmitterSpec>;
  /** Default transport sweeps per outer ion iteration when this kind emits (ehd.sweeps overrides). */
  defaultSweeps?(grid: GridGeom): number;
  /** IonCorona options for this kind's emitters (ehd.bodyEmitters may override relax / stepClip / gainMax). */
  ionDefaults?: { gainMax?: number; stepClip?: number; relax?: number };
}

// On globalThis, so a plugin that reaches this module through another path (a file: dependency's symlink)
// still registers with the runner's copy.
const kinds: Map<string, BodyKind> = ((globalThis as { __stonelabBodyKinds?: Map<string, BodyKind> }).__stonelabBodyKinds ??= new Map());

export function registerBodyKind(name: string, kind: BodyKind): void {
  kinds.set(name, kind);
}

export function bodyKind(name: string): BodyKind {
  const k = kinds.get(name);
  if (!k) throw new Error(`Solver3D: unknown body kind "${name}" (import the module that registers it; the Node runner takes --plugin=<module>)`);
  return k;
}

export function buildBodies(bodies: BodyConfig[], lz: number): Body[] {
  return bodies.map((b, index) => bodyKind(b.kind).build(b, { lz, index }));
}
