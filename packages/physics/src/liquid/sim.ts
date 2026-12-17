// A liquid tank (FlipSolver) as a Sim (stack/sim.ts): one slice per step, in which the solver
// takes as many CFL-limited substeps as the step's dt needs (up to `maxSubsteps`; past that it
// falls behind -- slow motion -- rather than overrun the frame).
import type { Domain, Field, Sim, Vec3 } from "../stack/sim.js";
import type { FlipSolver } from "./solver.js";

export class LiquidSim implements Sim {
  readonly label = "liquid";
  readonly slices = 1;
  /** Where the tank's corner sits in the host's world (m); the sea's roaming offset adds to it. */
  placement: Vec3 = [0, 0, 0];
  maxSubsteps = 4;
  private dt = 1 / 60;

  constructor(readonly solver: FlipSolver) {}

  get fields(): Record<string, Field> {
    const solver = this.solver, g = solver.grid;
    return {
      velocity: { buffer: solver.gridVel, layout: "faces", stride: 1, channels: ["m/s"] },
      phi: { buffer: solver.facePhi, layout: "faces", stride: 1, channels: ["liquid fraction"] },
      cellType: { buffer: solver.cellType, layout: "cell", stride: 1, channels: ["0 air, 1 liquid, 2 solid (u32)"], count: g.numCells },
      positions: { buffer: solver.positions, layout: "particles", stride: 4, channels: ["position m", ""], count: solver.numParticles },
      velocities: { buffer: solver.velocities, layout: "particles", stride: 4, channels: ["velocity m/s", ""], count: solver.numParticles },
    };
  }

  get time(): number { return this.solver.simTime; }
  get activeFraction(): number { return 1; }
  get domain(): Domain {
    const g = this.solver.grid, o = this.solver.seaOrigin, p = this.placement;
    return { origin: [p[0] + o[0], p[1], p[2] + o[1]], dx: g.dx, dims: [g.nx, g.ny, g.nz] };
  }

  beginStep(_encoder: GPUCommandEncoder, dt: number): void {
    this.dt = dt;
  }

  encodeSlice(encoder: GPUCommandEncoder, _slice: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    // (the substeps are many passes: empty passes carry the slice's timer around them)
    const tw = timestampWrites;
    if (tw?.beginningOfPassWriteIndex !== undefined) encoder.beginComputePass({ label: "liquid step start", timestampWrites: { querySet: tw.querySet, beginningOfPassWriteIndex: tw.beginningOfPassWriteIndex } }).end();
    this.solver.encodeFrame(encoder, this.dt, this.maxSubsteps);
    if (tw?.endOfPassWriteIndex !== undefined) encoder.beginComputePass({ label: "liquid step end", timestampWrites: { querySet: tw.querySet, endOfPassWriteIndex: tw.endOfPassWriteIndex } }).end();
  }

  beforeSubmit(): void {
    this.solver.afterEncode();
  }

  destroy(): void {
    this.solver.destroy();
  }
}
