import { FdtdSolver, type FdtdSource } from "@stonelab/physics/em/solver";
import { decimate, frequencyGrid, peaks, spectrum, type Peak } from "@stonelab/physics/em/spectrum";
import { EPS0, yeeCavityFrequency } from "@stonelab/physics/em/yee";
import type { Cell, Grid } from "./model.js";

// The microwave page's live EM: FdtdSolver on the heatpack's own grid, with the pack's
// permittivity and loss tangent, driven by an antenna you place and tune. Its time-averaged
// loss, sigma <|E|^2> with sigma = 2 pi f eps0 eps_r tan(delta), becomes the heat source.

export type Polarization = 0 | 1 | 2;

export interface Resonance {
  label: string;
  frequency: number;
  /** the one E component a TE mode with a zero index has (TE_m0p: y, TE_0np: x, TE_mn0: z);
   * null when every index is non-zero and E has several */
  polarization: Polarization | null;
}

export interface Spectrum {
  frequencies: Float64Array;
  magnitudes: Float64Array;
  peaks: Peak[];
  /** the record it came from, s */
  span: number;
}

export interface HeatDistribution {
  /** K/s per watt absorbed, per cell */
  unitSource: Float32Array;
  /** rms |E| per cell (arbitrary scale: the antenna's) and its largest value */
  rms: Float32Array;
  peakRms: number;
}

export class LiveEm {
  readonly solver: FdtdSolver;
  frequency: number;
  waveform: "continuous" | "pulse" = "continuous";
  polarization: Polarization = 1;
  antenna: Cell;
  /** the most EM steps a frame may run (the user's setting) */
  stepsPerFrame = 200;
  /** what this GPU actually keeps up with: shrinks when a frame's steps are still running when
   * the next frame comes, grows back toward stepsPerFrame when they finish in time */
  budget = 200;
  private inFlight = false;
  /** why the antenna could not be placed, if it could not */
  problem: string | null = null;
  /** the EM materials now (they follow the temperature when hot materials are on) */
  private permittivity: Float32Array;
  private lossTangent: Float32Array;
  /** the drive before a broadband ring, restored by setWaveform("continuous") */
  private ringing: { frequency: number } | null = null;

  /** null, or why this grid can't run live (FdtdSolver's cells are cubic). */
  static unsupported(grid: Grid): string | null {
    const close = (a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(a, b);
    if (!close(grid.dx, grid.dy) || !close(grid.dx, grid.dz)) return "live FDTD needs cubic cells; this pack's are not";
    return null;
  }

  constructor(
    device: GPUDevice,
    private readonly grid: Grid,
    private readonly coldPermittivity: Float32Array,
    private readonly coldLossTangent: Float32Array,
    frequency: number,
  ) {
    this.permittivity = coldPermittivity;
    this.lossTangent = coldLossTangent;
    this.frequency = frequency;
    this.antenna = { x: Math.floor(grid.nx / 2), y: Math.floor(grid.ny / 2), z: Math.floor(grid.nz / 2) };
    this.solver = new FdtdSolver(device, {
      dims: [grid.nx, grid.ny, grid.nz],
      dx: grid.dx,
      materials: this.materialsAt(frequency),
      averagePeriods: 8,
    });
    this.applySource();
  }

  /** The loss tangent as a conductivity at frequency f, so the time-domain solver loses what the
   * dielectric loses at the drive frequency. */
  materialsAt(frequency: number) {
    const conductivity = new Float32Array(this.permittivity.length);
    for (let i = 0; i < conductivity.length; i++) {
      conductivity[i] = 2 * Math.PI * frequency * EPS0 * this.permittivity[i]! * this.lossTangent[i]!;
    }
    return { permittivity: this.permittivity, conductivity };
  }

  setFrequency(frequency: number): void {
    this.frequency = frequency;
    this.solver.setMaterials(this.materialsAt(frequency));
    this.applySource();
  }

  setWaveform(waveform: "continuous" | "pulse"): void {
    this.waveform = waveform;
    if (waveform === "continuous" && this.ringing) {
      this.frequency = this.ringing.frequency;
      this.ringing = null;
      this.solver.setMaterials(this.materialsAt(this.frequency));
    }
    this.applySource();
  }

  /** Clears the field and fires a short pulse centred on `centre` that rings every resonance
   * within about +-40% of it: the spectrum then shows the cavity's modes.
   * setWaveform("continuous") returns to the drive. */
  ring(centre: number): void {
    if (!this.ringing) this.ringing = { frequency: this.frequency };
    this.waveform = "pulse";
    this.frequency = centre;
    this.solver.setMaterials(this.materialsAt(centre));
    this.applySource(0.5);
    // from an empty cavity, so the probe records only the ringing (reset also restarts the source)
    this.solver.reset();
  }

  /** New EM materials (e.g. hot ones: model.ts hotMaterials); the drive frequency stays. */
  setMaterials(permittivity: Float32Array, lossTangent: Float32Array): void {
    this.permittivity = permittivity;
    this.lossTangent = lossTangent;
    this.solver.setMaterials(this.materialsAt(this.frequency));
  }

  get coldMaterials(): { permittivity: Float32Array; lossTangent: Float32Array } {
    return { permittivity: this.coldPermittivity, lossTangent: this.coldLossTangent };
  }

  /** The probe's spectrum over [fMin, fMax] (the probe sits off the box's symmetry planes), its
   * strongest lines first; null while a read is in flight or before a few periods are recorded. */
  async spectrum(fMin: number, fMax: number, bins = 600): Promise<Spectrum | null> {
    const record = await this.solver.readProbe();
    if (!record || record.samples.length < 64) return null;
    // average down to ~4 samples per period of fMax: the DFT needs far fewer than one per step
    const factor = Math.max(1, Math.floor(1 / (4 * fMax * record.dt)));
    const samples = decimate(record.samples, factor);
    const span = samples.length * factor * record.dt;
    if (span * fMin < 3) return null;
    const frequencies = frequencyGrid(fMin, fMax, bins);
    const magnitudes = spectrum(samples, factor * record.dt, frequencies);
    return { frequencies, magnitudes, peaks: peaks(frequencies, magnitudes, { count: 8, minRelative: 0.02, minSeparation: 2.5 / span }), span };
  }

  setPolarization(p: Polarization): void {
    this.polarization = p;
    this.applySource();
  }

  setAntenna(cell: Cell): void {
    this.antenna = cell;
    this.applySource();
  }

  firePulse(): void {
    this.solver.restartSource();
  }

  /** The cavity's resonances in [fMin, fMax] on this grid (its exact discrete frequencies, for
   * a homogeneous fill), lowest first; empty when the fill varies. */
  resonances(fMin: number, fMax: number): Resonance[] {
    const eps = this.coldPermittivity[0]!;
    if (this.coldPermittivity.some((v) => Math.abs(v - eps) > 1e-6)) return [];
    const { nx, ny, nz, dx } = this.grid;
    const out: Resonance[] = [];
    for (let m = 0; m <= 4; m++) for (let n = 0; n <= 4; n++) for (let p = 0; p <= 4; p++) {
      const zeros = [m, n, p].filter((v) => v === 0).length;
      if (zeros > 1) continue;
      const f = yeeCavityFrequency([nx, ny, nz], dx, this.solver.dt, eps, [m, n, p]);
      if (!(f >= fMin && f <= fMax)) continue;
      const polarization: Polarization | null = zeros === 0 ? null : m === 0 ? 0 : n === 0 ? 1 : 2;
      out.push({ label: `${zeros === 0 ? "TE/TM" : "TE"}${m}${n}${p}`, frequency: f, polarization });
    }
    return out.sort((a, b) => a.frequency - b.frequency);
  }

  /** One frame's EM steps, unless the last frame's are still on the GPU: then none, and a
   * smaller budget, so a slow GPU lowers the EM rate instead of the page's frame rate. */
  step(): void {
    if (this.inFlight) {
      this.budget = Math.max(1, Math.floor(this.budget * 0.8));
      return;
    }
    this.budget = Math.min(this.stepsPerFrame, Math.ceil(this.budget * 1.1) + 1);
    this.solver.step(this.budget);
    this.inFlight = true;
    void this.solver.device.queue.onSubmittedWorkDone().then(() => (this.inFlight = false));
  }

  /** The live field's loss, normalised to 1 W: what the heat solver's source is per watt. Null
   * while a read is in flight or before the field holds any energy. */
  async heatDistribution(capacity: Float32Array, cellVolume: number): Promise<HeatDistribution | null> {
    const rms = await this.solver.readRms();
    if (!rms) return null;
    const sigma = this.materialsAt(this.frequency).conductivity;
    const loss = new Float32Array(rms.length);
    let total = 0;
    let peakRms = 0;
    for (let i = 0; i < rms.length; i++) {
      const e = rms[i]!;
      if (!Number.isFinite(e)) return null;
      peakRms = Math.max(peakRms, e);
      loss[i] = sigma[i]! * e * e;
      total += loss[i]! * cellVolume;
    }
    if (!(total > 0)) return { unitSource: new Float32Array(rms.length), rms, peakRms };
    const unitSource = new Float32Array(rms.length);
    for (let i = 0; i < rms.length; i++) unitSource[i] = loss[i]! / total / capacity[i]!;
    return { unitSource, rms, peakRms };
  }

  private applySource(pulseWidthPeriods = 3): void {
    const { dx } = this.grid;
    const centre: [number, number, number] = [(this.antenna.x + 0.5) * dx, (this.antenna.y + 0.5) * dx, (this.antenna.z + 0.5) * dx];
    const node = this.solver.nearestEdge(centre, this.polarization);
    if (node === null) {
      this.problem = "no live edge near that cell for this polarization";
      this.solver.setSource(null);
      return;
    }
    this.problem = null;
    const source: FdtdSource = {
      node,
      component: this.polarization,
      frequency: this.frequency,
      waveform: this.waveform,
      amplitude: 1,
      rampPeriods: 10,
      pulseWidthPeriods,
    };
    this.solver.setSource(source);
  }
}
