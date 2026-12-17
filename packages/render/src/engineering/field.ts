// Per-region scalar fields and their colour mapping: the overlay hook for any
// region-tallied quantity (heating per cell, power density, dose, cost...).

export type Rgb = [number, number, number];

/** Perceptually ordered colormaps as sRGB stops (matplotlib's, sampled at 9 points). */
export const COLORMAPS: Record<string, Rgb[]> = {
  inferno: [
    [0.001, 0.000, 0.014], [0.122, 0.047, 0.283], [0.336, 0.060, 0.429], [0.533, 0.134, 0.416],
    [0.729, 0.212, 0.333], [0.891, 0.347, 0.198], [0.978, 0.557, 0.034], [0.975, 0.785, 0.199], [0.988, 0.998, 0.645],
  ],
  viridis: [
    [0.267, 0.005, 0.329], [0.279, 0.175, 0.483], [0.230, 0.322, 0.546], [0.173, 0.449, 0.558],
    [0.128, 0.567, 0.551], [0.153, 0.683, 0.502], [0.361, 0.786, 0.388], [0.668, 0.862, 0.196], [0.993, 0.906, 0.144],
  ],
  magma: [
    [0.001, 0.000, 0.014], [0.113, 0.065, 0.277], [0.316, 0.072, 0.485], [0.513, 0.148, 0.508],
    [0.716, 0.215, 0.475], [0.904, 0.310, 0.388], [0.986, 0.535, 0.382], [0.996, 0.763, 0.545], [0.987, 0.991, 0.750],
  ],
};

// inferno without its near-black end: on a lit 3D surface black reads as shadow
COLORMAPS.heat = COLORMAPS.inferno!.slice(1);

export function sampleColormap(name: string, t: number): Rgb {
  const stops = COLORMAPS[name] ?? COLORMAPS.inferno!;
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i]!, b = stops[i + 1]!;
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function colormapCss(name: string, direction = "to right"): string {
  const stops = COLORMAPS[name] ?? COLORMAPS.inferno!;
  const parts = stops.map((c, i) => `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0}) ${((100 * i) / (stops.length - 1)).toFixed(1)}%`);
  return `linear-gradient(${direction}, ${parts.join(", ")})`;
}

export interface RegionValue {
  value: number;
  /** One standard deviation, same unit. */
  std?: number;
}

/** What every field carries besides its numbers: how to label and colour it. */
export interface FieldMeta {
  key: string;
  label: string;
  unit: string;
  scale: "linear" | "log";
  colormap: string;
  /** Where the numbers came from, shown next to the colour bar. */
  provenance: string;
}

/** A scalar per region id (a cell tally). */
export interface RegionField extends FieldMeta {
  values: Map<string, RegionValue>;
}

/** A regular (R, Z) grid, cell (i, j) spanning [r0 + i h, r0 + (i+1) h] x [z0 + j h, ...]
 * -- the same shape as @stonelab/physics/neutron's MapGrid. */
export interface Grid2D {
  r0: number;
  z0: number;
  h: number;
  nr: number;
  nz: number;
}

/** A scalar on an (R, Z) grid (a mesh tally); NaN marks cells with no data. */
export interface GridField extends FieldMeta {
  grid: Grid2D;
  /** values[j * nr + i]. */
  values: Float32Array;
}

export function isGridField(f: FieldMeta): f is GridField {
  return (f as GridField).grid !== undefined;
}

/** Value at (r, z), or NaN outside the grid. Nearest cell (a tally is constant per cell). */
export function sampleGrid(f: GridField, r: number, z: number): number {
  const g = f.grid;
  const i = Math.floor((r - g.r0) / g.h), j = Math.floor((z - g.z0) / g.h);
  if (i < 0 || j < 0 || i >= g.nr || j >= g.nz) return NaN;
  return f.values[j * g.nr + i]!;
}

/** Densities from a revolved mesh tally: `data[stride * (j * nr + i) + offset] * scale`
 * divided by the cell's swept volume 2 pi R h^2 (R at the cell centre). Zero tallies
 * become NaN (no score, not "zero"). */
export function gridFieldFromRevolvedTally(
  meta: FieldMeta, grid: Grid2D, data: ArrayLike<number>, opts: { stride?: number; offset?: number; scale?: number } = {},
): GridField {
  const stride = opts.stride ?? 1, off = opts.offset ?? 0, scale = opts.scale ?? 1;
  const out = new Float32Array(grid.nr * grid.nz);
  for (let j = 0; j < grid.nz; j++) {
    for (let i = 0; i < grid.nr; i++) {
      const R = grid.r0 + (i + 0.5) * grid.h;
      const v = data[stride * (j * grid.nr + i) + off]!;
      out[j * grid.nr + i] = v > 0 && R > 0 ? (v * scale) / (2 * Math.PI * R * grid.h * grid.h) : NaN;
    }
  }
  return { ...meta, grid, values: out };
}

/** Range of a grid field: log scales span [p-th percentile, max] of the scored cells, so a
 * few noisy deep-shield cells do not stretch the bar over ten decades. */
export function gridRange(f: GridField, lowPercentile = 0.01, opts: { mask?: (i: number) => boolean; highPercentile?: number; snapDecades?: boolean } = {}): FieldRange {
  const v: number[] = [];
  f.values.forEach((x, i) => {
    if (Number.isFinite(x) && (f.scale === "linear" || x > 0) && (!opts.mask || opts.mask(i))) v.push(x);
  });
  if (!v.length) return { min: 0, max: 1 };
  v.sort((a, b) => a - b);
  const lo = v[Math.floor(lowPercentile * (v.length - 1))]!, hi = v[Math.floor((opts.highPercentile ?? 1) * (v.length - 1))]!;
  if (f.scale === "log") {
    if (opts.snapDecades === false) return { min: lo, max: hi > lo ? hi : lo * 10 };
    return { min: 10 ** Math.floor(Math.log10(lo)), max: 10 ** Math.ceil(Math.log10(hi)) };
  }
  return { min: lo, max: hi === lo ? lo + 1 : hi };
}

/** A colormap as a 256 x 1 RGBA8 lookup table (sRGB). */
export function colormapLut(name: string, n = 256): Uint8Array {
  const out = new Uint8Array(n * 4);
  for (let k = 0; k < n; k++) {
    const c = sampleColormap(name, k / (n - 1));
    out.set([Math.round(c[0] * 255), Math.round(c[1] * 255), Math.round(c[2] * 255), 255], 4 * k);
  }
  return out;
}

/** Paints a grid field into RGBA pixels (row 0 = top = highest Z); no-data cells transparent. */
export function gridFieldImage(f: GridField, range: FieldRange): ImageData {
  const g = f.grid;
  const img = new ImageData(g.nr, g.nz);
  for (let j = 0; j < g.nz; j++) {
    for (let i = 0; i < g.nr; i++) {
      const v = f.values[j * g.nr + i]!;
      if (!Number.isFinite(v) || (f.scale === "log" && v <= 0)) continue;
      const c = sampleColormap(f.colormap, normalizedValue(f, range, v));
      const o = 4 * ((g.nz - 1 - j) * g.nr + i);
      img.data[o] = c[0] * 255; img.data[o + 1] = c[1] * 255; img.data[o + 2] = c[2] * 255; img.data[o + 3] = 255;
    }
  }
  return img;
}

export interface FieldRange {
  min: number;
  max: number;
}

export function fieldRange(field: RegionField, visible?: (id: string) => boolean): FieldRange {
  let min = Infinity, max = -Infinity;
  for (const [id, v] of field.values) {
    if (visible && !visible(id)) continue;
    if (!Number.isFinite(v.value)) continue;
    if (field.scale === "log" && v.value <= 0) continue;
    min = Math.min(min, v.value);
    max = Math.max(max, v.value);
  }
  if (!Number.isFinite(min)) return { min: 0, max: 1 };
  if (field.scale === "log") {
    // snap to whole decades: easier to read off a colour bar
    return { min: 10 ** Math.floor(Math.log10(min)), max: 10 ** Math.ceil(Math.log10(max)) };
  }
  return { min: Math.min(0, min), max: max === min ? min + 1 : max };
}

export function normalizedValue(field: FieldMeta, range: FieldRange, value: number): number {
  if (field.scale === "log") {
    if (value <= 0) return 0;
    return (Math.log10(value) - Math.log10(range.min)) / (Math.log10(range.max) - Math.log10(range.min));
  }
  return (value - range.min) / (range.max - range.min);
}

export function regionColor(field: RegionField, range: FieldRange, id: string): Rgb | null {
  const v = field.values.get(id);
  if (!v || !Number.isFinite(v.value)) return null;
  return sampleColormap(field.colormap, normalizedValue(field, range, v.value));
}

/** Tick values for a colour bar: decades for log, ~5 round steps for linear. */
export function fieldTicks(field: FieldMeta, range: FieldRange): number[] {
  if (field.scale === "log") {
    const out: number[] = [];
    const e0 = Math.floor(Math.log10(range.min)), e1 = Math.ceil(Math.log10(range.max));
    // under ~2.5 decades, 1-2-5 ticks; else decades
    const mult = Math.log10(range.max / range.min) < 2.5 ? [1, 2, 5] : [1];
    for (let e = e0; e <= e1; e++) for (const m of mult) {
      const v = m * 10 ** e;
      if (v >= range.min * 0.999 && v <= range.max * 1.001) out.push(v);
    }
    return out;
  }
  const span = range.max - range.min;
  const step0 = span / 5;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) ?? step0;
  const out: number[] = [];
  for (let v = Math.ceil(range.min / step) * step; v <= range.max + 1e-9 * span; v += step) out.push(v);
  return out;
}
