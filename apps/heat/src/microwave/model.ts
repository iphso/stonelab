// The microwave page's logic with no GPU and no DOM: the drive schedule, wall cells, statistics
// of a read-back temperature field, cross-sections, the history the chart and CSV come from,
// and the colour ramp the volume shader uses. Unit-tested in test/microwave-model.test.ts.

export interface Grid {
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  dy: number;
  dz: number;
}

/** How the magnetron is driven. `power` is the absorbed power while on (W); pulsed drive is on
 * for `duty` of every `period` (s of simulated time), starting on at t = 0. */
export interface Drive {
  power: number;
  mode: "continuous" | "pulsed";
  duty: number;
  period: number;
}

export function driveOn(drive: Drive, t: number): boolean {
  if (drive.mode === "continuous") return true;
  if (drive.duty >= 1) return true;
  if (drive.duty <= 0 || drive.period <= 0) return false;
  const phase = (t % drive.period) / drive.period;
  return phase < drive.duty;
}

/** Instantaneous absorbed power (W) at simulated time t. */
export function drivePower(drive: Drive, t: number): number {
  return driveOn(drive, t) ? drive.power : 0;
}

/** Time-averaged absorbed power (W). */
export function averagePower(drive: Drive): number {
  return drive.mode === "continuous" ? drive.power : drive.power * Math.min(1, Math.max(0, drive.duty));
}

/** 1.0 on the outer layer of cells (the walls of a box-shaped domain), 0.0 inside, (z, y, x). */
export function wallMask(grid: Pick<Grid, "nx" | "ny" | "nz">): Float32Array {
  const { nx, ny, nz } = grid;
  const mask = new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        if (x === 0 || y === 0 || z === 0 || x === nx - 1 || y === ny - 1 || z === nz - 1) {
          mask[(z * ny + y) * nx + x] = 1;
        }
      }
    }
  }
  return mask;
}

export interface FieldStats {
  /** Heat stored above ambient, sum of (T - ambient) * capacity * cellVolume (J) */
  heat: number;
  /** Largest, smallest and mean rise over ambient (K) */
  peak: number;
  low: number;
  mean: number;
  /** Index of the hottest cell */
  peakIndex: number;
  /** Cells that are NaN or infinite: an unstable step */
  nonFinite: number;
}

/** Over the active cells only (`active` > 0.5; all when omitted): inactive ones sit pinned at
 * ambient and take no part. */
export function fieldStats(
  values: ArrayLike<number>,
  ambient: number,
  capacity: ArrayLike<number>,
  cellVolume: number,
  active?: ArrayLike<number>,
): FieldStats {
  let heat = 0;
  let peak = -Infinity;
  let low = Infinity;
  let sum = 0;
  let peakIndex = 0;
  let nonFinite = 0;
  let finite = 0;
  for (let i = 0; i < values.length; i++) {
    if (active && !(active[i]! > 0.5)) continue;
    const v = values[i]!;
    if (!Number.isFinite(v)) {
      nonFinite++;
      continue;
    }
    const rise = v - ambient;
    heat += rise * capacity[i]! * cellVolume;
    sum += rise;
    finite++;
    if (rise > peak) {
      peak = rise;
      peakIndex = i;
    }
    if (rise < low) low = rise;
  }
  if (finite === 0) return { heat: NaN, peak: NaN, low: NaN, mean: NaN, peakIndex: 0, nonFinite };
  return { heat, peak, low, mean: sum / finite, peakIndex, nonFinite };
}

export type Axis = "x" | "y" | "z";

export interface Cell {
  x: number;
  y: number;
  z: number;
}

export function cellIndex(grid: Pick<Grid, "nx" | "ny">, c: Cell): number {
  return (c.z * grid.ny + c.y) * grid.nx + c.x;
}

export function cellOf(grid: Pick<Grid, "nx" | "ny">, index: number): Cell {
  const x = index % grid.nx;
  const y = Math.floor(index / grid.nx) % grid.ny;
  const z = Math.floor(index / (grid.nx * grid.ny));
  return { x, y, z };
}

export function axisLength(grid: Pick<Grid, "nx" | "ny" | "nz">, axis: Axis): number {
  return axis === "x" ? grid.nx : axis === "y" ? grid.ny : grid.nz;
}

/** The plane through `index` normal to `axis`, as a (rows, cols) image whose columns and rows
 * are the plane's horizontal and vertical axes: x-normal shows (z across, y up), y-normal
 * shows (x across, z up), z-normal shows (x across, y up). Row 0 is the top (largest v). */
export interface Slice {
  axis: Axis;
  index: number;
  cols: number;
  rows: number;
  /** names of the across and up axes */
  across: Axis;
  up: Axis;
  values: Float32Array;
  /** the 3D cell behind each pixel */
  cell(col: number, row: number): Cell;
}

export function slice(values: ArrayLike<number>, grid: Pick<Grid, "nx" | "ny" | "nz">, axis: Axis, index: number): Slice {
  const n = axisLength(grid, axis);
  const k = Math.min(Math.max(Math.round(index), 0), n - 1);
  const [across, up]: [Axis, Axis] = axis === "x" ? ["z", "y"] : axis === "y" ? ["x", "z"] : ["x", "y"];
  const cols = axisLength(grid, across);
  const rows = axisLength(grid, up);
  const cell = (col: number, row: number): Cell => {
    const c: Cell = { x: 0, y: 0, z: 0 };
    c[axis] = k;
    c[across] = col;
    c[up] = rows - 1 - row;
    return c;
  };
  const out = new Float32Array(cols * rows);
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      out[row * cols + col] = values[cellIndex(grid, cell(col, row))]!;
    }
  }
  return { axis, index: k, cols, rows, across, up, values: out, cell };
}

export interface Sample {
  /** simulated time (s) */
  t: number;
  /** rises over ambient (K) */
  peak: number;
  mean: number;
  probe: number;
  /** J */
  absorbed: number;
  stored: number;
  /** instantaneous absorbed power (W) */
  power: number;
}

/** Samples over time, at most `capacity`: when full, every other sample is dropped, so the
 * history always spans the whole run at a coarser spacing. */
export class History {
  private samples: Sample[] = [];

  constructor(readonly capacity = 720) {
    if (capacity < 4) throw new Error("history capacity must be at least 4");
  }

  get length(): number {
    return this.samples.length;
  }

  get all(): readonly Sample[] {
    return this.samples;
  }

  push(sample: Sample): void {
    const last = this.samples.at(-1);
    if (last && sample.t < last.t) this.samples = []; // time went backwards: a reset
    this.samples.push(sample);
    if (this.samples.length > this.capacity) {
      this.samples = this.samples.filter((_, i) => i % 2 === 0 || i === this.samples.length - 1);
    }
  }

  clear(): void {
    this.samples = [];
  }

  toCSV(ambient: number): string {
    const header = "time_s,peak_C,mean_C,probe_C,absorbed_J,stored_J,power_W";
    const rows = this.samples.map((s) =>
      [s.t, s.peak + ambient, s.mean + ambient, s.probe + ambient, s.absorbed, s.stored, s.power]
        .map((v) => (Number.isFinite(v) ? Number(v.toPrecision(8)).toString() : ""))
        .join(","),
    );
    return [header, ...rows].join("\n") + "\n";
  }
}

/** volume.wgsl's heatingRamp, for the 2D views: dull red through orange to near-white. */
export function heatingRamp(h: number): [number, number, number] {
  const x = Math.min(Math.max(h, 0), 1);
  const mix = (a: number[], b: number[], s: number): [number, number, number] => [
    a[0]! + (b[0]! - a[0]!) * s,
    a[1]! + (b[1]! - a[1]!) * s,
    a[2]! + (b[2]! - a[2]!) * s,
  ];
  const red = [0.45, 0.04, 0.02];
  const orange = [0.98, 0.38, 0.06];
  const yellow = [1.0, 0.82, 0.3];
  const white = [1.0, 0.97, 0.88];
  if (x < 0.4) return mix(red, orange, x / 0.4);
  if (x < 0.8) return mix(orange, yellow, (x - 0.4) / 0.4);
  return mix(yellow, white, (x - 0.8) / 0.2);
}

/** How a dielectric's EM properties follow its temperature (illustrative, alumina-like by default):
 * eps(T) = eps(T0) (1 + epsPerKelvin (T - T0)); tan(delta)(T) = tan(delta)(T0) 2^((T - T0) / lossDoubling).
 * Most ceramics' loss rises steeply when hot, which is what lets a hot spot run away. */
export interface HotMaterial {
  enabled: boolean;
  epsPerKelvin: number;
  /** K over which the loss tangent doubles */
  lossDoubling: number;
}

export const ALUMINA_LIKE: HotMaterial = { enabled: false, epsPerKelvin: 1.2e-4, lossDoubling: 200 };

/** The EM materials at the current temperatures (active cells only; the rest keep their cold
 * values). Below ambient nothing changes, so a cooled wall never goes lossless or below eps 1. */
export function hotMaterials(
  permittivity: ArrayLike<number>,
  lossTangent: ArrayLike<number>,
  temperature: ArrayLike<number>,
  ambient: number,
  model: HotMaterial,
  active?: ArrayLike<number>,
): { permittivity: Float32Array; lossTangent: Float32Array } {
  const eps = Float32Array.from(permittivity);
  const tand = Float32Array.from(lossTangent);
  if (!model.enabled) return { permittivity: eps, lossTangent: tand };
  for (let i = 0; i < eps.length; i++) {
    if (active && !(active[i]! > 0.5)) continue;
    const rise = Math.max(0, temperature[i]! - ambient);
    eps[i] = Math.max(1, eps[i]! * (1 + model.epsPerKelvin * rise));
    tand[i] = tand[i]! * 2 ** (rise / Math.max(model.lossDoubling, 1e-6));
  }
  return { permittivity: eps, lossTangent: tand };
}

/** Round "nice" tick values covering [lo, hi], about `count` of them. */
export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? 10 * magnitude;
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

/** "1 h 05 min", "42 min", "18 s" for simulated time. */
export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 60) return `${seconds.toFixed(0)} s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return `${hours} h ${String(minutes % 60).padStart(2, "0")} min`;
}
