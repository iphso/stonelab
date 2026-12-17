// The contract every live solver in @stonelab/physics meets, so one scheduler can pace any of
// them, a host world can place them, and renderers and couplings can find their state.
//
// A step is `slices` GPU passes (fire: forces, pressure, transport, combustion; a solver with
// no natural split has one). The scheduler calls beginStep once, then encodeSlice(0 .. slices-1)
// in order -- possibly spread over several frames, so nothing may assume the slices of a step
// share a command buffer. Steps have a fixed size chosen by the scheduler; a solver that needs
// smaller ones (a CFL limit) substeps inside its slice.
import type { Dims } from "../grid/grid.js";

export type Vec3 = [number, number, number];

/** Where a solver's grid sits in the host's world: metres, y up. The box spans
 * origin .. origin + dims * dx. Hosts with a floating origin keep their own offset and hand
 * solvers world positions; nothing here is relative to a camera. */
export interface Domain {
  readonly origin: Readonly<Vec3>;
  readonly dx: number;
  readonly dims: Dims;
}

/** A named GPU field a renderer, a coupling or a host can read without knowing the solver. */
export interface Field {
  readonly buffer: GPUBuffer;
  /** cell: one value per cell (i + nx*(j + ny*k)); faces: MAC faces (grid.ts layout);
   * column: one value per (i, k); particles: `count` records of `stride` floats;
   * nodes: one record per grid node (i + (nx+1)*(j + (ny+1)*k)), e.g. Yee E and H (em/yee.ts). */
  readonly layout: "cell" | "faces" | "column" | "particles" | "nodes";
  /** Floats per record (1 = f32, 4 = vec4f, ...) and what each channel holds (with units). */
  readonly stride: number;
  readonly channels: readonly string[];
  readonly count?: number;
}

export interface Sim {
  readonly label: string;
  readonly slices: number;
  /** Simulated seconds so far. */
  readonly time: number;
  readonly domain: Domain;
  /** The fields this solver offers (by name; see each solver for the list). */
  readonly fields: Readonly<Record<string, Field>>;
  /** Fraction of the grid doing work (sparse solvers; 1 for dense): what a step costs scales with it. */
  readonly activeFraction: number;
  beginStep(encoder: GPUCommandEncoder, dt: number): void;
  encodeSlice(encoder: GPUCommandEncoder, slice: number, timestampWrites?: GPUComputePassTimestampWrites): void;
  /** Called at the end of Scheduler.frame, before its encoder is submitted: solvers that record
   * their per-step uniforms as staged copies (a frame may hold two steps) upload them here. */
  beforeSubmit?(): void;
  destroy(): void;
}
