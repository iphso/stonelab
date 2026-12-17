// Tensor-product grids for cold plates: every axis is a list of face coordinates, so every box of
// the geometry (base plate, fins, channels, lid) can sit exactly on grid planes. With the material
// interfaces on faces, conduction between two materials is a plain series resistance across one
// face -- no cut cells, no volume-fraction conductivity (which the research found to give 80-96%
// along-wall error for walls under two cells thick).
//
// Stretching uses smooth tanh maps of a uniform computational coordinate, so refining an axis
// (doubling n) refines every cell by close to a factor of two and grid-convergence studies see a
// smooth grid family -- a geometric series with a fixed ratio would not.

/** One segment of an axis: `length` metres split into `n` cells, optionally clustered. */
export interface Segment {
  length: number;
  n: number;
  /** Clustering toward the segment's ends: "both" (walls on both sides), "start" or "end". */
  cluster?: "both" | "start" | "end";
  /** tanh stretching strength; 0 or absent is uniform. ~2 gives an end/middle size ratio of ~5-6. */
  beta?: number;
}

/** Face coordinates of one axis, starting at `origin`, from consecutive segments. */
export function axisFaces(segments: readonly Segment[], origin = 0): Float64Array {
  const total = segments.reduce((s, g) => s + g.n, 0);
  const faces = new Float64Array(total + 1);
  let x0 = origin;
  let m = 0;
  faces[0] = origin;
  for (const seg of segments) {
    if (!(seg.n >= 1) || !(seg.length > 0)) throw new Error(`axisFaces: bad segment ${JSON.stringify(seg)}`);
    const beta = seg.beta ?? 0;
    for (let i = 1; i <= seg.n; i++) {
      const xi = i / seg.n;
      faces[++m] = i === seg.n ? x0 + seg.length : x0 + seg.length * stretch(xi, beta, seg.cluster ?? "both");
    }
    x0 += seg.length;
  }
  return faces;
}

function stretch(xi: number, beta: number, cluster: "both" | "start" | "end"): number {
  if (beta <= 0) return xi;
  const t = Math.tanh(beta);
  if (cluster === "both") return 0.5 * (1 + Math.tanh(beta * (2 * xi - 1)) / t);
  if (cluster === "start") return 1 + Math.tanh(beta * (xi - 1)) / t;
  return Math.tanh(beta * xi) / t;
}

export function uniformFaces(a: number, b: number, n: number): Float64Array {
  return axisFaces([{ length: b - a, n }], a);
}

/** Cell-centred tensor grid. Cell (i, j, k) has linear index i + nx (j + ny k). */
export class Grid3 {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly n: number;
  /** Face coordinates, lengths nx+1, ny+1, nz+1. */
  readonly xf: Float64Array;
  readonly yf: Float64Array;
  readonly zf: Float64Array;
  /** Cell centres and widths. */
  readonly xc: Float64Array;
  readonly yc: Float64Array;
  readonly zc: Float64Array;
  readonly dx: Float64Array;
  readonly dy: Float64Array;
  readonly dz: Float64Array;

  constructor(xf: Float64Array, yf: Float64Array, zf: Float64Array) {
    for (const [name, f] of [["x", xf], ["y", yf], ["z", zf]] as const) {
      if (f.length < 2) throw new Error(`Grid3: axis ${name} needs at least one cell`);
      for (let i = 1; i < f.length; i++) if (!(f[i]! > f[i - 1]!)) throw new Error(`Grid3: axis ${name} faces not increasing at ${i}`);
    }
    this.xf = xf;
    this.yf = yf;
    this.zf = zf;
    this.nx = xf.length - 1;
    this.ny = yf.length - 1;
    this.nz = zf.length - 1;
    this.n = this.nx * this.ny * this.nz;
    const cells = (f: Float64Array) => {
      const c = new Float64Array(f.length - 1);
      const d = new Float64Array(f.length - 1);
      for (let i = 0; i < c.length; i++) {
        c[i] = 0.5 * (f[i]! + f[i + 1]!);
        d[i] = f[i + 1]! - f[i]!;
      }
      return [c, d] as const;
    };
    [this.xc, this.dx] = cells(xf);
    [this.yc, this.dy] = cells(yf);
    [this.zc, this.dz] = cells(zf);
  }

  idx(i: number, j: number, k: number): number {
    return i + this.nx * (j + this.ny * k);
  }

  volume(i: number, j: number, k: number): number {
    return this.dx[i]! * this.dy[j]! * this.dz[k]!;
  }

  /** Index range [lo, hi) of cells whose centres lie in [a, b] along an axis. */
  static range(centres: Float64Array, a: number, b: number): [number, number] {
    let lo = 0;
    while (lo < centres.length && centres[lo]! < a) lo++;
    let hi = lo;
    while (hi < centres.length && centres[hi]! <= b) hi++;
    return [lo, hi];
  }
}

/** Axis-aligned box [x0, x1] x [y0, y1] x [z0, z1], metres. */
export type Box = readonly [number, number, number, number, number, number];

/**
 * Sets `mat` to `id` for every cell whose centre is inside `box`. Throws if a box plane does not
 * coincide with a grid face (to `tol` of the local cell size): a box that cuts cells would put a
 * material interface inside a cell, which this conduction model deliberately does not represent.
 */
export function paintBox(grid: Grid3, mat: Uint8Array, box: Box, id: number, tol = 1e-9): void {
  const axes = [
    [grid.xf, box[0], box[1]],
    [grid.yf, box[2], box[3]],
    [grid.zf, box[4], box[5]],
  ] as const;
  for (const [f, a, b] of axes) {
    for (const p of [a, b]) {
      if (p <= f[0]! || p >= f[f.length - 1]!) continue; // on or beyond the domain boundary: fine
      if (!onFace(f, p, tol)) throw new Error(`paintBox: plane ${p} is not a grid face; add it to the axis segments`);
    }
  }
  const [i0, i1] = Grid3.range(grid.xc, box[0], box[1]);
  const [j0, j1] = Grid3.range(grid.yc, box[2], box[3]);
  const [k0, k1] = Grid3.range(grid.zc, box[4], box[5]);
  for (let k = k0; k < k1; k++)
    for (let j = j0; j < j1; j++)
      for (let i = i0; i < i1; i++) mat[grid.idx(i, j, k)] = id;
}

function onFace(f: Float64Array, p: number, tol: number): boolean {
  for (let i = 0; i < f.length; i++) {
    const h = Math.min(i > 0 ? f[i]! - f[i - 1]! : Infinity, i < f.length - 1 ? f[i + 1]! - f[i]! : Infinity);
    if (Math.abs(f[i]! - p) <= tol * h) return true;
  }
  return false;
}
