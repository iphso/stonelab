import { createStorageBuffer, defineKernel, readBuffers, uploadFloat32, type BoundSpecKernel } from "webgpu-compute-kit";
import { DIFFUSE, DIFFUSE_PARAMS as PARAMS, DIFFUSE_WORKGROUP as WORKGROUP_SIZE } from "./shaders/diffuse.js";
import type { Heatpack } from "./heatpack.js";
import { requireField } from "./heatpack.js";

export interface DrivingParams {
  amplitude: number;
  period: number;
}

/** Runs stonelab.heat.Heat3D's conservative diffusion step live, on the GPU, via
 * diffuse.wgsl -- ping-ponging between two temperature buffers every substep
 * (never destroyed/recreated, so there's no per-frame buffer churn here to pool:
 * webgpu-compute-kit's BufferPool/generation-slot pipelining exists for a
 * dynamic graph interpreter's per-node buffer allocation pressure, which this
 * fixed-topology solver simply doesn't have -- every buffer is allocated once,
 * up front, and reused for the solver's entire lifetime). Still uses the kit's
 * device-agnostic buffer helpers, defineKernel (shaders/diffuse.ts is the kernel's
 * spec), and its readBuffers for the periodic verification-readback in
 * `readTemperature`. */
export class HeatSolver {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly dx: number;
  readonly dy: number;
  readonly dz: number;
  readonly dt: number;
  readonly ambientTemperature: number;

  /** Absolute substep index since this solver was created -- matches
   * heat3d_volume.py's `driven_time = step * config.dt` convention exactly, so
   * the driven face's value at any given stepIndex matches the Python reference
   * bit-for-bit (same formula, same t). */
  stepIndex = 0;

  private readonly device: GPUDevice;
  /** The diffuse kernel bound once per ping-pong direction (A->B and B->A), so a
   * substep never rebuilds a bind group. */
  private readonly kernelAtoB: BoundSpecKernel;
  private readonly kernelBtoA: BoundSpecKernel;
  private readonly paramsBuffer: GPUBuffer;
  private readonly conductivityBuffer: GPUBuffer;
  private readonly capacityBuffer: GPUBuffer;
  private readonly fixedMaskBuffer: GPUBuffer;
  private readonly drivenMaskBuffer: GPUBuffer;
  private readonly sourceBuffer: GPUBuffer;
  private readonly bufferA: GPUBuffer;
  private readonly bufferB: GPUBuffer;
  /** True when `bufferA` holds the current live state (and `bufferB` is the
   * next write target); false the other way around. */
  private aIsCurrent = true;
  private readonly dispatchGrid: { x: number; y: number; z: number };

  constructor(device: GPUDevice, pack: Heatpack) {
    this.device = device;
    const { grid, dt, ambientTemperature } = pack.manifest;
    this.nx = grid.nx;
    this.ny = grid.ny;
    this.nz = grid.nz;
    this.dx = grid.dx;
    this.dy = grid.dy;
    this.dz = grid.dz;
    this.dt = dt;
    this.ambientTemperature = ambientTemperature;

    const cellCount = this.nx * this.ny * this.nz;
    const initial = new Float32Array(cellCount).fill(ambientTemperature);
    this.bufferA = uploadFloat32(device, initial);
    this.bufferB = createStorageBuffer(device, cellCount * 4);

    this.conductivityBuffer = uploadFloat32(device, requireField(pack, "conductivity"));
    this.capacityBuffer = uploadFloat32(device, requireField(pack, "volumetricHeatCapacity"));
    this.fixedMaskBuffer = uploadFloat32(device, requireField(pack, "fixedMask"));
    this.drivenMaskBuffer = uploadFloat32(device, requireField(pack, "drivenMask"));
    this.sourceBuffer = uploadFloat32(device, pack.fields.get("source") ?? new Float32Array(cellCount));

    const kernel = defineKernel(device, DIFFUSE);
    this.paramsBuffer = kernel.createUniform("params", {
      nx: this.nx,
      ny: this.ny,
      nz: this.nz,
      dt: this.dt,
      dx: grid.dx,
      dy: grid.dy,
      dz: grid.dz,
      ambientTemperature,
      drivenValue: ambientTemperature,
    });

    const fields = {
      params: this.paramsBuffer,
      conductivity: this.conductivityBuffer,
      capacity: this.capacityBuffer,
      fixedMask: this.fixedMaskBuffer,
      drivenMask: this.drivenMaskBuffer,
      source: this.sourceBuffer,
    };
    this.kernelAtoB = kernel.bind({ ...fields, temperatureIn: this.bufferA, temperatureOut: this.bufferB }, "diffuse A->B");
    this.kernelBtoA = kernel.bind({ ...fields, temperatureIn: this.bufferB, temperatureOut: this.bufferA }, "diffuse B->A");
    this.dispatchGrid = {
      x: Math.ceil(this.nx / WORKGROUP_SIZE),
      y: Math.ceil(this.ny / WORKGROUP_SIZE),
      z: Math.ceil(this.nz / WORKGROUP_SIZE),
    };
  }

  /** The buffer currently holding live simulation state -- bind this (not the
   * other ping-pong buffer) when reading or rendering the current frame. */
  get currentBuffer(): GPUBuffer {
    return this.aIsCurrent ? this.bufferA : this.bufferB;
  }

  /** Advances `substeps` solver steps. Each substep is its own encoder/submit
   * (not batched into one) because each one needs a different `drivenValue`
   * written into the shared params uniform before it dispatches -- batching
   * would let every writeBuffer call race ahead of the encoder's dispatches,
   * which don't actually execute until submit (see this file's module
   * comment... — the batched form would silently apply only the *last*
   * substep's driven value to every dispatch). Per-submit overhead is
   * negligible at the substep counts a real-time UI actually needs. */
  step(substeps: number, driving: DrivingParams): void {
    const omega = (2 * Math.PI) / driving.period;
    for (let i = 0; i < substeps; i++) {
      const t = this.stepIndex * this.dt;
      const drivenValue = this.ambientTemperature + driving.amplitude * Math.cos(omega * t);
      this.device.queue.writeBuffer(
        this.paramsBuffer,
        0,
        PARAMS.pack({
          nx: this.nx,
          ny: this.ny,
          nz: this.nz,
          dt: this.dt,
          dx: this.dx,
          dy: this.dy,
          dz: this.dz,
          ambientTemperature: this.ambientTemperature,
          drivenValue,
        }),
      );

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      (this.aIsCurrent ? this.kernelAtoB : this.kernelBtoA).run(pass, this.dispatchGrid.x, this.dispatchGrid.y, this.dispatchGrid.z);
      pass.end();
      this.device.queue.submit([encoder.finish()]);

      this.aIsCurrent = !this.aIsCurrent;
      this.stepIndex++;
    }
  }

  /** Replaces the per-cell source term (K/s) -- e.g. the microwave page rescaling an EM mode's
   * absorbed power live. Takes effect from the next substep. */
  setSource(values: Float32Array): void {
    if (values.length !== this.nx * this.ny * this.nz) {
      throw new Error(`source has ${values.length} cells, expected ${this.nx * this.ny * this.nz}`);
    }
    this.device.queue.writeBuffer(this.sourceBuffer, 0, values as Float32Array<ArrayBuffer>);
  }

  /** Replaces which cells are pinned at ambient (1.0) -- e.g. the microwave page holding the
   * cavity's outer cell layer at ambient for cooled walls. Takes effect from the next substep. */
  setFixedMask(values: Float32Array): void {
    if (values.length !== this.nx * this.ny * this.nz) {
      throw new Error(`fixed mask has ${values.length} cells, expected ${this.nx * this.ny * this.nz}`);
    }
    this.device.queue.writeBuffer(this.fixedMaskBuffer, 0, values as Float32Array<ArrayBuffer>);
  }

  /** Back to the uniform ambient start, at step 0. */
  reset(): void {
    const initial = new Float32Array(this.nx * this.ny * this.nz).fill(this.ambientTemperature);
    this.device.queue.writeBuffer(this.bufferA, 0, initial);
    this.aIsCurrent = true;
    this.stepIndex = 0;
  }

  /** Reads back the full current temperature field. Cheap enough (a few KB to
   * a few hundred KB for the grid sizes this scenario uses) to call
   * periodically for a live verification readout, but not meant to be
   * awaited every rendered frame -- see main.ts's slower verification
   * interval. */
  async readTemperature(): Promise<Float32Array> {
    const [values] = await readBuffers(this.device, [
      { buffer: this.currentBuffer, byteLength: this.nx * this.ny * this.nz * 4 },
    ]);
    return values!;
  }
}
