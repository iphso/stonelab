// Trees as fuel: a procedural oak (./oak, adapted from Loom) turned into what burns.
//
// The skeleton is a graph of branch nodes with pipe-model radii. Every segment becomes wood of
// its own thickness -- trunk and limbs as logs, branches as kindling, the fine ends as twigs --
// and every branch tip carries a clump of leaves. Leaf mass comes from leaf area, not from the
// tree's size: leaf area index x crown area / specific leaf area (a broadleaf's ~15 m^2 per kg).
// Live wood and leaves are wet (live fuel moisture ~60-100%); they have to dry before they burn,
// which is why a tree takes a big fire under it to catch.
//
// The fuel is rasterised here on the CPU (tens of thousands of segments: too many for the GPU
// deposit pass) into a FuelField the solver merges in one step. Mass is conserved: sticks
// thinner than a cell are splatted trilinearly along their length; thicker wood fills the cells
// its cylinder covers.
import type { Grid } from "../grid/grid.js";
import { FUEL_KINDS, WOOD_DENSITY, type FuelKindName, type FuelPiece } from "./fuel.js";
import { Rng } from "./oak/rng.js";
import { buildSkeleton, Kind, type Skeleton } from "./oak/skeleton.js";

export interface TreeSpec {
  /** The oak's seed: each seed is a specimen. */
  seed: number;
  /** Size relative to the showcase oak (~24 m crown, 14 m tall); 0.3 is a ~7 m tree. */
  scale: number;
  /** Where the trunk stands (x, z in metres). */
  base: [number, number];
  /** Live fuel moisture (kg water per kg dry) of the leaves and the wood; drought lowers both. */
  foliageMoisture?: number;
  woodMoisture?: number;
  /** Leaf area index over the crown (m^2 of leaf per m^2 of ground), default 4. */
  leafAreaIndex?: number;
}

export interface TreeFuel {
  /** Per cell: dry fuel kg/m^3, water kg/m^3, sum of m/d, kind index of most mass (FuelField). */
  field: Float32Array<ArrayBuffer>;
  /** The wood the renderer draws. */
  pieces: FuelPiece[];
  /** The leaves the renderer draws: 8 floats each (position, size | yaw, pitch, hash, -). */
  leaves: Float32Array<ArrayBuffer>;
  wood: number;
  foliage: number;
}

const skeletons = new Map<number, Skeleton>();
/** The oak takes a few seconds to grow: grow each seed once. */
export function oakSkeleton(seed: number): Skeleton {
  let s = skeletons.get(seed);
  if (!s) skeletons.set(seed, (s = buildSkeleton(seed)));
  return s;
}

/** The kind of fuel a piece of wood of radius r (m) is, by its diameter. */
export function woodKind(r: number): FuelKindName {
  return 2 * r < 0.012 ? "twigs" : 2 * r < 0.05 ? "kindling" : "logs";
}

class Raster {
  readonly mass: Float32Array;
  readonly water: Float32Array;
  readonly surf: Float32Array;
  readonly byKind: Float32Array;
  readonly nk = 6;
  constructor(readonly dims: readonly [number, number, number], readonly dx: number, readonly origin: readonly [number, number, number] = [0, 0, 0]) {
    const n = dims[0] * dims[1] * dims[2];
    this.mass = new Float32Array(n);
    this.water = new Float32Array(n);
    this.surf = new Float32Array(n);
    this.byKind = new Float32Array(n * this.nk);
  }
  private addCell(i: number, j: number, k: number, kg: number, kind: FuelKindName, moisture: number): void {
    const [nx, ny, nz] = this.dims;
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz || kg <= 0) return;
    const c = i + nx * (j + ny * k), rho = kg / this.dx ** 3, kd = FUEL_KINDS[kind];
    this.mass[c] = this.mass[c]! + rho;
    this.water[c] = this.water[c]! + rho * moisture;
    this.surf[c] = this.surf[c]! + rho / kd.diameter;
    this.byKind[c * this.nk + kd.index] = this.byKind[c * this.nk + kd.index]! + rho;
  }
  /** kg at a point (m), trilinearly over the 8 nearest cells. */
  splat(x: number, y: number, z: number, kg: number, kind: FuelKindName, moisture: number): void {
    x -= this.origin[0];
    z -= this.origin[2];
    const u = x / this.dx - 0.5, v = Math.max(y / this.dx - 0.5, 0), w = z / this.dx - 0.5;
    const i = Math.floor(u), j = Math.floor(v), k = Math.floor(w);
    const fu = u - i, fv = v - j, fw = w - k;
    for (let n = 0; n < 8; n++) {
      const a = n & 1, b = (n >> 1) & 1, c = (n >> 2) & 1;
      this.addCell(i + a, j + b, k + c, kg * (a ? fu : 1 - fu) * (b ? fv : 1 - fv) * (c ? fw : 1 - fw), kind, moisture);
    }
  }
  /** A segment of wood from p to q of radius r. */
  stick(pw: number[], qw: number[], r: number, kind: FuelKindName, moisture: number): void {
    const o = this.origin;
    const p = [pw[0]! - o[0], pw[1]!, pw[2]! - o[2]], q = [qw[0]! - o[0], qw[1]!, qw[2]! - o[2]];
    const d = [q[0]! - p[0]!, q[1]! - p[1]!, q[2]! - p[2]!], L = Math.hypot(d[0]!, d[1]!, d[2]!);
    if (L < 1e-6) return;
    const kg = WOOD_DENSITY * Math.PI * r * r * L, dx = this.dx;
    if (r < 0.5 * dx) {
      const n = Math.max(1, Math.ceil(L / (0.5 * dx)));
      for (let s = 0; s < n; s++) {
        const t = (s + 0.5) / n;
        this.splat(pw[0]! + d[0]! * t, pw[1]! + d[1]! * t, pw[2]! + d[2]! * t, kg / n, kind, moisture);
      }
      return;
    }
    // a thick limb: the cells inside its cylinder (no end caps: the chain's segments meet)
    const u = d.map((v) => v / L);
    const lo = [0, 1, 2].map((a) => Math.floor((Math.min(p[a]!, q[a]!) - r) / dx - 0.5));
    const hi = [0, 1, 2].map((a) => Math.ceil((Math.max(p[a]!, q[a]!) + r) / dx - 0.5));
    const cells: [number, number, number, number][] = [];
    let total = 0;
    for (let k = lo[2]!; k <= hi[2]!; k++) for (let j = lo[1]!; j <= hi[1]!; j++) for (let i = lo[0]!; i <= hi[0]!; i++) {
      const c = [(i + 0.5) * dx - p[0]!, (j + 0.5) * dx - p[1]!, (k + 0.5) * dx - p[2]!];
      const t = c[0]! * u[0]! + c[1]! * u[1]! + c[2]! * u[2]!;
      if (t < 0 || t >= L) continue;
      const dist = Math.hypot(c[0]! - u[0]! * t, c[1]! - u[1]! * t, c[2]! - u[2]! * t);
      const fill = Math.min(1, Math.max(0, (r + 0.5 * dx - dist) / dx));
      if (fill > 0) { cells.push([i, j, k, fill]); total += fill; }
    }
    // the segment's mass shared over the cells it covers (exact mass; the cells fill to their share)
    if (total <= 0) { this.splat(pw[0]! + d[0]! / 2, pw[1]! + d[1]! / 2, pw[2]! + d[2]! / 2, kg, kind, moisture); return; }
    for (const [i, j, k, fill] of cells) this.addCell(i, j, k, (kg * fill) / total, kind, moisture);
  }
  /** The FuelField the solver merges. */
  field(): Float32Array<ArrayBuffer> {
    const n = this.mass.length, out = new Float32Array(n * 4);
    for (let c = 0; c < n; c++) {
      if (this.mass[c]! <= 0) continue;
      let best = 0, kind = 0;
      for (let k = 1; k < this.nk; k++) if (this.byKind[c * this.nk + k]! > best) { best = this.byKind[c * this.nk + k]!; kind = k; }
      // solid wood can't be denser than wood
      const cap = Math.min(1, WOOD_DENSITY / this.mass[c]!);
      out.set([this.mass[c]! * cap, this.water[c]! * cap, this.surf[c]! * cap, kind], c * 4);
    }
    return out;
  }
}

/** The oak as fuel in `grid`: its field, its wood to draw and its leaves. */
export function oakFuel(grid: Pick<Grid, "dims" | "dx">, spec: TreeSpec, origin: readonly [number, number, number] = [0, 0, 0]): TreeFuel {
  const sk = oakSkeleton(spec.seed), s = spec.scale;
  const raster = new Raster(grid.dims, grid.dx, origin);
  const fm = spec.foliageMoisture ?? FUEL_KINDS.foliage.moisture, wm = spec.woodMoisture ?? 0.6;
  const at = (i: number) => [spec.base[0] + sk.x[i]! * s, sk.y[i]! * s, spec.base[1] + sk.z[i]! * s];
  const pieces: FuelPiece[] = [];
  let wood = 0;
  const tips: number[] = [];
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let i = 0; i < sk.n; i++) {
    const par = sk.parent[i]!;
    if (sk.kind[i] === Kind.Root) continue;
    if (sk.children[i]!.every((c) => sk.kind[c] === Kind.Root)) tips.push(i);
    if (par < 0) continue;
    const p = at(par), q = at(i), r = 0.5 * (sk.r[i]! + sk.r[par]!) * s;
    const kind = woodKind(r);
    raster.stick(p, q, r, kind, wm);
    const d = [q[0]! - p[0]!, q[1]! - p[1]!, q[2]! - p[2]!], L = Math.hypot(d[0]!, d[1]!, d[2]!);
    wood += WOOD_DENSITY * Math.PI * r * r * L;
    x0 = Math.min(x0, q[0]!); x1 = Math.max(x1, q[0]!); z0 = Math.min(z0, q[2]!); z1 = Math.max(z1, q[2]!);
    pieces.push({
      kind, center: [(p[0]! + q[0]!) / 2, (p[1]! + q[1]!) / 2, (p[2]! + q[2]!) / 2],
      angle: Math.atan2(d[2]!, d[0]!), tilt: Math.asin(Math.max(-1, Math.min(1, d[1]! / L))),
      // overlap the next segment a little so the chain reads as one branch
      length: L + r, radius: r, refLoad: 0,
    });
  }
  // leaves: a clump on every tip, its mass from the crown's leaf area
  const crownArea = Math.PI * 0.25 * (x1 - x0) * (z1 - z0);
  const foliage = ((spec.leafAreaIndex ?? 4) * crownArea) / 15;
  const rng = new Rng(spec.seed * 7919 + 1);
  // a smaller tree has fewer, smaller leaves per twig (else a sapling is a hedge)
  const small = Math.min(1, s / 0.3);
  const clump = 0.5 * s, perTip = Math.max(1, Math.round(16 * small ** 1.5)), leafSize = 0.06 * Math.sqrt(small);
  const leaves = new Float32Array(tips.length * perTip * 8);
  tips.forEach((t, n) => {
    const c = at(t);
    for (let k = 0; k < 3; k++) {
      raster.splat(c[0]! + rng.gauss(clump * 0.4), c[1]! + rng.gauss(clump * 0.3), c[2]! + rng.gauss(clump * 0.4), foliage / tips.length / 3, "foliage", fm);
    }
    for (let k = 0; k < perTip; k++) {
      const o = (n * perTip + k) * 8;
      leaves.set([c[0]! + rng.gauss(clump * 0.45), c[1]! + rng.gauss(clump * 0.3) + 0.15 * clump, c[2]! + rng.gauss(clump * 0.45), leafSize * (0.7 + 0.6 * rng.next()), rng.next() * 6.2832, rng.range(0.2, 1.3), rng.next(), 0], o);
    }
  });
  // each leaf's cell: what fraction of its fuel is leaves (the renderer drops leaves as that
  // share burns away)
  const [nx, ny, nz] = grid.dims;
  for (let o = 0; o < leaves.length; o += 8) {
    const i = Math.min(nx - 1, Math.max(0, Math.floor((leaves[o]! - origin[0]) / grid.dx)));
    const j = Math.min(ny - 1, Math.max(0, Math.floor(leaves[o + 1]! / grid.dx)));
    const k = Math.min(nz - 1, Math.max(0, Math.floor((leaves[o + 2]! - origin[2]) / grid.dx)));
    const c = i + nx * (j + ny * k);
    leaves[o + 7] = raster.mass[c]! > 0 ? raster.byKind[c * raster.nk + FUEL_KINDS.foliage.index]! / raster.mass[c]! : 0;
  }
  return { field: raster.field(), pieces, leaves, wood, foliage };
}
