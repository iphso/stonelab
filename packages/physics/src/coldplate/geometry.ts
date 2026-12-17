// Geometry import: a cold plate from triangle meshes (STL, OBJ, GLB via mesh/io.ts) instead of a
// hand-written case. Each part is a closed mesh with a material (metal body, coolant volume, lid,
// TIM...); later parts overwrite earlier ones where they overlap, so "body, then fluid volume" is the
// usual order. Output is an ordinary ChtProblem, solved by the same solvers as the built-in cases.
//
//  1. Grid. Machined plates are mostly axis-aligned: channel walls, fins, floors and lids are planes.
//     Every plane that carries an axis-normal face of the mesh becomes a grid face, and the gaps
//     between planes are filled with cells of about `cellSize` (at least `minCells` per gap). So those
//     walls sit exactly on faces, as in the hand-built cases (no cut cells, true wall distances,
//     exact mass fluxes). Surfaces that are not axis-aligned (pins, bends, fillets) cut cells: the
//     cells are whole, but wall shear and the coolant/solid conduction see the true wall position
//     (cutCellWalls).
//  2. Cells. A ray along x through every (y, z) column of cell centres; a cell is inside a part when
//     the winding number of the part's surface at its centre is positive (outward normals, or the
//     mesh's orientation flipped when its signed volume is negative). Winding numbers keep overlapping
//     shells (a union exported as separate bodies) right; a column whose winding does not return to
//     zero is a leak (the mesh is not closed) and is counted in `diagnostics`. The ray is offset by
//     ~1e-7 cell so it never passes exactly through an edge or vertex.
//  3. Ports. Where the coolant reaches the parts' bounding box, it is open. Each port picks one
//     opening (by side, and the point nearest `near` when a side has several) and extends it outward
//     by a straight stub (`extend`), so the inlet profile can develop and the outlet sits away from
//     jets and recirculation (see parallelPlate.ts). Inlets get a uniform velocity = flow / opening
//     area as voxelised, so the mass flow is exact; outlets a fixed pressure. Openings that are not
//     ports are closed by the surroundings.
//  4. Everything outside the parts is `background` (air by default, k 0.026): it pads the box and the
//     port stubs, and conducts almost nothing.

import type { Mesh } from "../mesh/io.js";
import type { ChtProblem, Coolant } from "./cht.js";
import type { BoundaryPatch, Material } from "./conduction.js";
import type { FlowPatch, FlowSide } from "./flow.js";
import { Grid3, axisFaces, type Segment } from "./grid.js";

export interface MeshPart {
  name: string;
  mesh: Mesh;
  /** Index into `materials`; the coolant volume uses `fluidMaterial`. */
  material: number;
}

export interface PortSpec {
  name?: string;
  side: FlowSide;
  /** A point on the opening (mesh units, the side's two tangential coordinates in axis order:
   *  x-sides y,z; y-sides x,z; z-sides x,y). Needed when the side has more than one opening. */
  near?: readonly [number, number];
  /** Straight stub length, m (default 10 mm; 0 puts the boundary on the plate face). */
  extend?: number;
  kind: "inlet" | "outlet";
  /** Inlet volumetric flow, m^3/s. */
  flowRate?: number;
  /** Outlet static pressure, Pa (default 0). */
  p?: number;
}

export interface HeaterSpec {
  name?: string;
  side: "x-" | "x+" | "y-" | "y+" | "z-" | "z+";
  /** Footprint, mesh units, in the side's tangential coordinates (as `near`); absent: the whole side
   *  of the parts' box. */
  rect?: readonly [number, number, number, number];
  /** Total power, W, spread uniformly over the solid faces in the footprint. */
  power: number;
}

export interface ImportSpec {
  parts: readonly MeshPart[];
  /** Mesh units: "mm", "m", or metres per unit. Required: CAD exports are usually mm, and a wrong
   *  guess is a factor of 1000. */
  units: "mm" | "m" | number;
  /** Materials by index; the coolant's slot takes its k from `coolant`. The background (air) is
   *  appended after them. */
  materials: readonly Material[];
  fluidMaterial: number;
  coolant: Coolant;
  Tin: number;
  ports: readonly PortSpec[];
  heaters: readonly HeaterSpec[];
  /** Target cell size, m (per axis, or one value). */
  cellSize: number | readonly [number, number, number];
  /** Minimum cells between two feature planes (default 3: thin walls and narrow channels still get
   *  a resolved profile). */
  minCells?: number;
  /** Feature planes closer than this (m) are merged, to avoid sliver cells (default 0.1 cell). */
  mergeGap?: number;
  /** Cells along each port stub (default 8, clustered toward the plate). */
  stubCells?: number;
  background?: Material;
  /** Contact resistances between material pairs. */
  contacts?: ChtProblem["contacts"];
  /** Refuse grids larger than this (default 4e6 cells). */
  maxCells?: number;
  /** Cut-cell walls (cutCellWalls -> FlowProblem.wallDist): wall shear at the true wall distance where
   *  surfaces cut cells; default true. Body-fitted (axis-aligned) walls are unaffected. "apertures":
   *  in addition the flow sees cut surfaces through partial face areas and cells (cutCellApertures ->
   *  ChtProblem.cut), which also removes the blockage of stair-stepped curved walls -- needed where
   *  separation from a curved wall matters (turbulent pin fins: pinfin_ames). */
  cutCells?: boolean | "apertures";
}

export interface Opening {
  side: FlowSide;
  /** Cells (tangential indices a, b) on the plate-boundary layer. */
  cells: [number, number][];
  /** Area, m^2, centroid [u, v] and face-aligned bounding rect [u0, u1, v0, v1], m. */
  area: number;
  centroid: [number, number];
  rect: [number, number, number, number];
}

export interface ImportedPlate extends ChtProblem {
  /** Parts' bounding box, m: [x0, x1, y0, y1, z0, z1]. */
  box: [number, number, number, number, number, number];
  openings: Opening[];
  ports: { spec: PortSpec; opening: Opening; velocity?: number }[];
  /** Heater footprints as flux patches, and their total power, W. */
  heaterPatches: BoundaryPatch[];
  power: number;
  flowRate: number;
  diagnostics: { planes: [number, number, number]; leaks: Record<string, number>; cells: Record<string, number>; unusedOpenings: number;
    /** Fluid/solid cell links, those with a cut-cell wall distance, and those with no mesh crossing
     *  (port-stub side walls, which lie outside the meshes, are counted here). */
    wallLinks?: { links: number; cut: number; missing: number } };
}

const SIDES: FlowSide[] = ["x-", "x+", "y-", "y+", "z-", "z+"];

function unitScale(u: ImportSpec["units"]): number {
  if (u === "mm") return 1e-3;
  if (u === "m") return 1;
  if (!(u > 0)) throw new Error("importPlate: units must be 'mm', 'm' or a positive scale");
  return u;
}

/** Bounding box of meshes, scaled: [lo, hi] per axis. */
export function meshBox(meshes: readonly Mesh[], scale = 1): [number, number][] {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const m of meshes)
    for (let i = 0; i < m.positions.length; i += 3)
      for (let a = 0; a < 3; a++) {
        const v = m.positions[i + a]! * scale;
        lo[a] = Math.min(lo[a]!, v);
        hi[a] = Math.max(hi[a]!, v);
      }
  return [0, 1, 2].map((a) => [lo[a]!, hi[a]!] as [number, number]);
}

/** Coordinates (scaled) of the planes normal to `axis` that carry mesh faces: triangles whose three
 *  vertices share that coordinate to `tol` (scaled units). Sorted, de-duplicated to `tol`. */
export function featurePlanes(meshes: readonly Mesh[], axis: number, scale: number, tol: number): number[] {
  const out: number[] = [];
  for (const m of meshes) {
    const p = m.positions, ix = m.indices;
    for (let t = 0; t < ix.length; t += 3) {
      const a = p[3 * ix[t]! + axis]! * scale, b = p[3 * ix[t + 1]! + axis]! * scale, c = p[3 * ix[t + 2]! + axis]! * scale;
      if (Math.abs(a - b) <= tol && Math.abs(a - c) <= tol) out.push((a + b + c) / 3);
    }
  }
  out.sort((u, v) => u - v);
  const uniq: number[] = [];
  for (const v of out) if (!uniq.length || v - uniq[uniq.length - 1]! > tol) uniq.push(v);
  return uniq;
}

/** Axis segments from `lo` to `hi` with a face at every plane: each gap gets max(minCells,
 *  ceil(gap / h)) uniform cells. Planes closer than `merge` collapse into one. */
export function planeSegments(planes: readonly number[], lo: number, hi: number, h: number, minCells: number, merge: number): Segment[] {
  const pts = [lo];
  for (const p of planes) if (p > lo + merge && p < hi - merge && p - pts[pts.length - 1]! > merge) pts.push(p);
  pts.push(hi);
  const segs: Segment[] = [];
  for (let i = 1; i < pts.length; i++) {
    const L = pts[i]! - pts[i - 1]!;
    segs.push({ length: L, n: Math.max(minCells, Math.ceil(L / h - 1e-9)) });
  }
  return segs;
}

/**
 * Cells whose centres are inside a closed mesh (positive winding number), by one ray along x per
 * (y, z) column. Returns the mask and the number of leaking columns (winding not back to zero).
 */
export function voxelizeMesh(grid: Grid3, mesh: Mesh, scale: number): { inside: Uint8Array; leaks: number } {
  const { nx, ny, nz } = grid;
  const p = mesh.positions, ix = mesh.indices;
  // Orientation from the signed volume (divergence theorem): flip the crossing signs if inward.
  const orient = signedVolume(mesh) < 0 ? -1 : 1;
  const cols: (number[] | undefined)[] = new Array(ny * nz);
  // Tie-breaking offset of the ray, a small irrational-looking fraction of the local cell.
  const ey = (j: number) => 3.1415927e-7 * grid.dy[j]!, ez = (k: number) => 1.7320508e-7 * grid.dz[k]!;
  for (let t = 0; t < ix.length; t += 3) {
    const a = 3 * ix[t]!, b = 3 * ix[t + 1]!, c = 3 * ix[t + 2]!;
    const ax = p[a]! * scale, ay = p[a + 1]! * scale, az = p[a + 2]! * scale;
    const bx = p[b]! * scale, by = p[b + 1]! * scale, bz = p[b + 2]! * scale;
    const cx = p[c]! * scale, cy = p[c + 1]! * scale, cz = p[c + 2]! * scale;
    const det = (by - ay) * (cz - az) - (bz - az) * (cy - ay); // 2 x projected area, sign = sign of n_x
    if (det === 0) continue; // edge-on to the ray: never crossed
    const [j0, j1] = Grid3.range(grid.yc, Math.min(ay, by, cy) - 1e-12, Math.max(ay, by, cy) + 1e-12);
    const [k0, k1] = Grid3.range(grid.zc, Math.min(az, bz, cz) - 1e-12, Math.max(az, bz, cz) + 1e-12);
    const s = (det > 0 ? 1 : -1) * orient;
    for (let k = k0; k < k1; k++)
      for (let j = j0; j < j1; j++) {
        const py = grid.yc[j]! + ey(j), pz = grid.zc[k]! + ez(k);
        // Edge functions of the projected triangle; inside when all share the sign of det.
        const w0 = (by - py) * (cz - pz) - (bz - pz) * (cy - py);
        const w1 = (cy - py) * (az - pz) - (cz - pz) * (ay - py);
        const w2 = (ay - py) * (bz - pz) - (az - pz) * (by - py);
        if (det > 0 ? w0 < 0 || w1 < 0 || w2 < 0 : w0 > 0 || w1 > 0 || w2 > 0) continue;
        const x = (w0 * ax + w1 * bx + w2 * cx) / det;
        const col = (cols[j + ny * k] ??= []);
        col.push(x, s);
      }
  }
  const inside = new Uint8Array(grid.n);
  let leaks = 0;
  for (let q = 0; q < ny * nz; q++) {
    const col = cols[q];
    if (!col) continue;
    const order = Array.from({ length: col.length / 2 }, (_, i) => i).sort((u, v) => col[2 * u]! - col[2 * v]!);
    let w = 0, m = 0;
    const j = q % ny, k = Math.floor(q / ny);
    for (let i = 0; i < nx; i++) {
      const xc = grid.xc[i]!;
      while (m < order.length && col[2 * order[m]!]! < xc) w -= col[2 * order[m++]! + 1]!; // +x normal: leaving
      if (w > 0) inside[grid.idx(i, j, k)] = 1;
    }
    while (m < order.length) w -= col[2 * order[m++]! + 1]!;
    if (w !== 0) leaks++;
  }
  return { inside, leaks };
}

/**
 * Cut-cell wall distances (FlowProblem.wallDist): for every fluid cell whose neighbour along an axis
 * is not fluid, the distance from its centre to the nearest mesh surface crossing between the two
 * centres, by casting the line of cell centres along each axis against every triangle. Index
 * 6 c + 2 axis + (1 if +). A crossing within 1e-6 of the cell face is left at 0 (wall on the face),
 * so body-fitted walls are exactly as without cut cells. Returns the array and the number of
 * fluid/solid links that had no crossing (left on the face; a mesh/voxel disagreement).
 */
export function cutCellWalls(grid: Grid3, isFluid: (c: number) => boolean, meshes: readonly Mesh[], scale: number): { wallDist: Float32Array; links: number; cut: number; missing: number } {
  const N = [grid.nx, grid.ny, grid.nz], C = [grid.xc, grid.yc, grid.zc], D = [grid.dx, grid.dy, grid.dz];
  const wd = new Float64Array(6 * grid.n).fill(Infinity);
  const P = [0, 0, 0], Q = [0, 0, 0], R = [0, 0, 0], ijk = [0, 0, 0];
  for (const mesh of meshes) {
    const p = mesh.positions, ix = mesh.indices;
    for (let t = 0; t < ix.length; t += 3) {
      for (let d = 0; d < 3; d++) { P[d] = p[3 * ix[t]! + d]! * scale; Q[d] = p[3 * ix[t + 1]! + d]! * scale; R[d] = p[3 * ix[t + 2]! + d]! * scale; }
      for (let a = 0; a < 3; a++) {
        const b1 = a === 0 ? 1 : 0, b2 = a === 2 ? 1 : 2;
        const det = (Q[b1]! - P[b1]!) * (R[b2]! - P[b2]!) - (Q[b2]! - P[b2]!) * (R[b1]! - P[b1]!);
        if (det === 0) continue; // parallel to lines along a
        const e1 = 1e-9 * Math.abs(det);
        const [u0, u1] = Grid3.range(C[b1]!, Math.min(P[b1]!, Q[b1]!, R[b1]!) - 1e-12, Math.max(P[b1]!, Q[b1]!, R[b1]!) + 1e-12);
        const [v0, v1] = Grid3.range(C[b2]!, Math.min(P[b2]!, Q[b2]!, R[b2]!) - 1e-12, Math.max(P[b2]!, Q[b2]!, R[b2]!) + 1e-12);
        const sg = det > 0 ? 1 : -1;
        for (let v = v0; v < v1; v++)
          for (let u = u0; u < u1; u++) {
            const pu = C[b1]![u]!, pv = C[b2]![v]!;
            // Inclusive edge tests (a line through an edge is found by both triangles: harmless here).
            const w0 = sg * ((Q[b1]! - pu) * (R[b2]! - pv) - (Q[b2]! - pv) * (R[b1]! - pu));
            const w1 = sg * ((R[b1]! - pu) * (P[b2]! - pv) - (R[b2]! - pv) * (P[b1]! - pu));
            const w2 = sg * ((P[b1]! - pu) * (Q[b2]! - pv) - (P[b2]! - pv) * (Q[b1]! - pu));
            if (w0 < -e1 || w1 < -e1 || w2 < -e1) continue;
            const x = (w0 * P[a]! + w1 * Q[a]! + w2 * R[a]!) / (w0 + w1 + w2);
            // Cells i, i+1 along a with centres around x.
            const c = C[a]!;
            let lo = 0, hi = N[a]! - 1;
            if (x <= c[0]! || x >= c[hi]!) continue;
            while (hi - lo > 1) { const m = (lo + hi) >> 1; if (c[m]! <= x) lo = m; else hi = m; }
            ijk[a] = lo; ijk[b1] = u; ijk[b2] = v;
            const cL = grid.idx(ijk[0]!, ijk[1]!, ijk[2]!);
            ijk[a] = lo + 1;
            const cU = grid.idx(ijk[0]!, ijk[1]!, ijk[2]!);
            const fL = isFluid(cL), fU = isFluid(cU);
            if (fL === fU) continue;
            if (fL) { const o = 6 * cL + 2 * a + 1; wd[o] = Math.min(wd[o]!, x - c[lo]!); }
            else { const o = 6 * cU + 2 * a; wd[o] = Math.min(wd[o]!, c[lo + 1]! - x); }
          }
      }
    }
  }
  const out = new Float32Array(6 * grid.n);
  let links = 0, cut = 0, missing = 0;
  for (let c = 0; c < grid.n; c++) {
    if (!isFluid(c)) continue;
    const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
    const at = [i, j, k];
    for (let a = 0; a < 3; a++)
      for (let side = 0; side < 2; side++) {
        const t = at[a]! + (side ? 1 : -1);
        if (t < 0 || t >= N[a]!) continue;
        const nb = [i, j, k]; nb[a] = t;
        if (isFluid(grid.idx(nb[0]!, nb[1]!, nb[2]!))) continue;
        links++;
        const w = wd[6 * c + 2 * a + side]!, h = 0.5 * D[a]![at[a]!]!;
        if (!Number.isFinite(w)) { missing++; continue; }
        if (Math.abs(w - h) <= 1e-6 * h) continue;
        out[6 * c + 2 * a + side] = Math.max(w, 1e-3 * h);
        cut++;
      }
  }
  return { wallDist: out, links, cut, missing };
}

/**
 * Cut cells for the flow (FlowProblem.apert): the open (fluid) fraction of every velocity face and the
 * fluid volume fraction of every cell, where closed solid meshes (`meshes`, positive winding = solid)
 * cut the cells of a candidate region (`isCandidate`: the cells that are coolant or inside one of the
 * meshes; other materials stay closed). Sampled on lines along each axis, `sub` x `sub` (default 8 x 8) lines per cell
 * cross-section: a line's winding number gives, exactly along the line, which face planes it crosses
 * inside the solid and (lines along x) the length of each cell it spends outside.
 *
 * `fluidInside`: true, the meshes enclose the coolant instead (a bore or a coolant volume); or per mesh,
 * layered parts as importPlate's (a point belongs to the last mesh containing it, coolant where that
 * mesh's flag is true, not coolant outside every mesh). Box-side faces are sampled just inside the box.
 *
 * Flow cells (`fluid`) are the candidates with a fluid fraction above `minFrac`; a face is open when
 * both its cells are flow cells, with its sampled open fraction (fractions below 1e-3 close it). With
 * these the momentum and continuity equations see the body through partial areas (FAVOR, Hirt &
 * Sicilian 1985) instead of whole blocked cells: at high Reynolds number a stair-stepped pin trips
 * separation at its corners (pinfin_ames: the body-fitted OpenFOAM SST f 0.055, OpenFOAM on the same
 * pins castellated 0.112, this solver's stair-stepped pins 0.13).
 */
export function cutCellApertures(grid: Grid3, isCandidate: (c: number) => boolean, meshes: readonly Mesh[], scale: number, sub = 8, minFrac = 0.02, fluidInside: boolean | readonly boolean[] = false): { fluid: Uint8Array; vfrac: Float32Array; apert: [Float32Array, Float32Array, Float32Array]; cutFaces: number; cutCells: number } {
  const N = [grid.nx, grid.ny, grid.nz], F = [grid.xf, grid.yf, grid.zf], D = [grid.dx, grid.dy, grid.dz];
  const { nx, ny, nz, n } = grid;
  const fd = [[nx + 1, ny, nz], [nx, ny + 1, nz], [nx, ny, nz + 1]] as const;
  // Solid (inside) sample counts per face and per cell (outside length along x lines), s^2 per cross-cell.
  const faceIn = fd.map((d) => new Float32Array(d[0] * d[1] * d[2]));
  const cellOut = new Float64Array(n).fill(-1); // -1: no line crossed a triangle in this cell's column
  const s2 = sub * sub;
  // Sample coordinates along each axis: sub per cell, with an irrational-looking jitter (no ties).
  const S = F.map((f, b) => {
    const out = new Float64Array(N[b]! * sub);
    for (let i = 0; i < N[b]!; i++) for (let q = 0; q < sub; q++) out[i * sub + q] = f[i]! + ((q + 0.5 + (b + 1) * 1.234567e-6) / sub) * D[b]![i]!;
    return out;
  });
  const orient = meshes.map((m) => (signedVolume(m) < 0 ? -1 : 1));
  const partFluid = typeof fluidInside === "boolean" ? meshes.map(() => fluidInside) : fluidInside;
  const outsideFluid = typeof fluidInside === "boolean" ? !fluidInside : false;
  const nm = meshes.length;
  const P = [0, 0, 0], Q = [0, 0, 0], R = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    const b1 = a === 0 ? 1 : 0, b2 = a === 2 ? 1 : 2;
    const n1 = S[b1]!.length;
    const lines = new Map<number, number[]>();
    meshes.forEach((mesh, mi) => {
      const p = mesh.positions, ix = mesh.indices;
      for (let t = 0; t < ix.length; t += 3) {
        for (let d = 0; d < 3; d++) { P[d] = p[3 * ix[t]! + d]! * scale; Q[d] = p[3 * ix[t + 1]! + d]! * scale; R[d] = p[3 * ix[t + 2]! + d]! * scale; }
        const det = (Q[b1]! - P[b1]!) * (R[b2]! - P[b2]!) - (Q[b2]! - P[b2]!) * (R[b1]! - P[b1]!);
        if (det === 0) continue;
        // (b1, b2) is the cyclic pair after a except for a = y, where it is (x, z) = -(z, x).
        const sgn = (det > 0 ? 1 : -1) * orient[mi]! * (a === 1 ? -1 : 1);
        const [u0, u1] = Grid3.range(S[b1]!, Math.min(P[b1]!, Q[b1]!, R[b1]!), Math.max(P[b1]!, Q[b1]!, R[b1]!));
        const [v0, v1] = Grid3.range(S[b2]!, Math.min(P[b2]!, Q[b2]!, R[b2]!), Math.max(P[b2]!, Q[b2]!, R[b2]!));
        for (let v = v0; v < v1; v++)
          for (let u = u0; u < u1; u++) {
            const pu = S[b1]![u]!, pv = S[b2]![v]!;
            const w0 = (Q[b1]! - pu) * (R[b2]! - pv) - (Q[b2]! - pv) * (R[b1]! - pu);
            const w1 = (R[b1]! - pu) * (P[b2]! - pv) - (R[b2]! - pv) * (P[b1]! - pu);
            const w2 = (P[b1]! - pu) * (Q[b2]! - pv) - (P[b2]! - pv) * (Q[b1]! - pu);
            if (det > 0 ? w0 < 0 || w1 < 0 || w2 < 0 : w0 > 0 || w1 > 0 || w2 > 0) continue;
            const x = (w0 * P[a]! + w1 * Q[a]! + w2 * R[a]!) / det;
            const key = u + n1 * v;
            let l = lines.get(key);
            if (!l) lines.set(key, (l = []));
            l.push(x, sgn, mi);
          }
      }
    });
    const f = F[a]!, Na = N[a]!, [d0, d1] = fd[a]!;
    const ijk = [0, 0, 0];
    for (const [key, l] of lines) {
      const u = key % n1, v = Math.floor(key / n1);
      ijk[b1] = Math.floor(u / sub); ijk[b2] = Math.floor(v / sub);
      const order = Array.from({ length: l.length / 3 }, (_, i) => i).sort((p0, p1) => l[3 * p0]! - l[3 * p1]!);
      // Intervals of this line whose state (coolant or not) differs from the state outside every mesh:
      // the solid with solid meshes in coolant, the coolant with coolant meshes (per-mesh windings; the
      // last mesh containing a point decides).
      const iv: number[] = [];
      const wind = new Float64Array(nm);
      const flipped = () => { for (let q = nm - 1; q >= 0; q--) if (wind[q]! > 0) return partFluid[q] !== outsideFluid; return false; };
      let start = 0;
      for (const o of order) {
        const was = flipped();
        wind[l[3 * o + 2]!] -= l[3 * o + 1]!; // +normal along a: leaving that mesh
        const now = flipped();
        if (!was && now) start = l[3 * o]!;
        else if (was && !now) iv.push(start, l[3 * o]!);
      }
      if (iv.length === 0 && outsideFluid) continue;
      // Faces along the line.
      let m = 0;
      for (let i = 0; i <= Na; i++) {
        const x = i === 0 ? f[0]! + 1e-6 * D[a]![0]! : i === Na ? f[Na]! - 1e-6 * D[a]![Na - 1]! : f[i]!;
        while (m < iv.length && iv[m + 1]! < x) m += 2;
        if (m < iv.length && iv[m]! <= x && x <= iv[m + 1]!) {
          ijk[a] = i;
          faceIn[a]![ijk[0]! + d0 * (ijk[1]! + d1 * ijk[2]!)] += 1;
        }
      }
      if (a !== 0) continue;
      // Cells along x: inside length per cell.
      for (let i = 0; i < Na; i++) {
        const x0 = f[i]!, x1 = f[i + 1]!;
        let len = 0;
        for (let q = 0; q < iv.length; q += 2) len += Math.max(0, Math.min(x1, iv[q + 1]!) - Math.max(x0, iv[q]!));
        if (len <= 0) continue;
        const c = grid.idx(i, ijk[1]!, ijk[2]!);
        if (cellOut[c]! < 0) cellOut[c] = s2;
        cellOut[c] -= len / (x1 - x0);
      }
    }
  }
  const vfrac = new Float32Array(n), fluid = new Uint8Array(n);
  let cutCells = 0;
  for (let c = 0; c < n; c++) {
    if (!isCandidate(c)) continue;
    const out = cellOut[c]! < 0 ? 1 : Math.max(0, cellOut[c]! / s2);
    vfrac[c] = outsideFluid ? out : 1 - out;
    if (vfrac[c]! > minFrac) fluid[c] = 1;
    if (vfrac[c]! > minFrac && vfrac[c]! < 1) cutCells++;
  }
  let cutFaces = 0;
  const apert = fd.map(([d0, d1, d2], a) => {
    const out = new Float32Array(d0 * d1 * d2);
    const ijk = [0, 0, 0];
    for (let k = 0; k < d2; k++)
      for (let j = 0; j < d1; j++)
        for (let i = 0; i < d0; i++) {
          const fi = i + d0 * (j + d1 * k);
          ijk[0] = i; ijk[1] = j; ijk[2] = k;
          const t = ijk[a]!;
          // Domain-side faces: open if their cell is a flow cell (the patches decide what they are).
          const lo = [...ijk]; lo[a] = t - 1;
          const cL = t > 0 ? grid.idx(lo[0]!, lo[1]!, lo[2]!) : -1, cU = t < N[a]! ? grid.idx(i, j, k) : -1;
          if ((cL >= 0 && !fluid[cL]) || (cU >= 0 && !fluid[cU])) continue;
          const A = outsideFluid ? 1 - faceIn[a]![fi]! / s2 : faceIn[a]![fi]! / s2;
          out[fi] = A < 1e-3 ? 0 : A;
          if (A >= 1e-3 && A < 1) cutFaces++;
        }
    return out;
  }) as [Float32Array, Float32Array, Float32Array];
  return { fluid, vfrac, apert, cutFaces, cutCells };
}

/** Axis of a side, and its two tangential axes in order. */
function sideAxes(side: FlowSide): [number, number, number, boolean] {
  const a = side[0] === "x" ? 0 : side[0] === "y" ? 1 : 2;
  const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
  return [a, b1, b2, side[1] === "+"];
}

/** Openings: connected (4-neighbour) groups of fluid cells on layer `layer` of side `side`. */
export function findOpenings(grid: Grid3, isFluid: (c: number) => boolean, side: FlowSide, layer: number): Opening[] {
  const [a, b1, b2] = sideAxes(side);
  const N = [grid.nx, grid.ny, grid.nz], C = [grid.xc, grid.yc, grid.zc], F = [grid.xf, grid.yf, grid.zf], D = [grid.dx, grid.dy, grid.dz];
  const na = N[b1]!, nb = N[b2]!;
  const cell = (r: number, q: number) => { const ijk = [0, 0, 0]; ijk[a] = layer; ijk[b1] = r; ijk[b2] = q; return grid.idx(ijk[0]!, ijk[1]!, ijk[2]!); };
  const seen = new Uint8Array(na * nb);
  const out: Opening[] = [];
  for (let q0 = 0; q0 < nb; q0++)
    for (let r0 = 0; r0 < na; r0++) {
      if (seen[r0 + na * q0] || !isFluid(cell(r0, q0))) continue;
      const cells: [number, number][] = [];
      const stack = [[r0, q0]];
      seen[r0 + na * q0] = 1;
      while (stack.length) {
        const [r, q] = stack.pop()!;
        cells.push([r!, q!]);
        for (const [dr, dq] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
          const rr = r! + dr, qq = q! + dq;
          if (rr < 0 || qq < 0 || rr >= na || qq >= nb || seen[rr + na * qq] || !isFluid(cell(rr, qq))) continue;
          seen[rr + na * qq] = 1;
          stack.push([rr, qq]);
        }
      }
      let area = 0, cu = 0, cv = 0;
      const rect: [number, number, number, number] = [Infinity, -Infinity, Infinity, -Infinity];
      for (const [r, q] of cells) {
        const dA = D[b1]![r]! * D[b2]![q]!;
        area += dA; cu += C[b1]![r]! * dA; cv += C[b2]![q]! * dA;
        rect[0] = Math.min(rect[0], F[b1]![r]!); rect[1] = Math.max(rect[1], F[b1]![r + 1]!);
        rect[2] = Math.min(rect[2], F[b2]![q]!); rect[3] = Math.max(rect[3], F[b2]![q + 1]!);
      }
      out.push({ side, cells, area, centroid: [cu / area, cv / area], rect });
    }
  return out;
}

/** The coolant openings on the parts' box, before any ports are chosen (for a UI that offers them):
 *  the same grid and voxelisation as importPlate without port stubs. Centroids and rects are in m,
 *  in the side's tangential coordinates (PortSpec.near takes mesh units: divide by the unit scale). */
export function findPlateOpenings(s: Omit<ImportSpec, "ports" | "heaters">): { openings: Opening[]; grid: Grid3; leaks: Record<string, number> } {
  const p = voxelizePlate({ ...s, ports: [], heaters: [] }, false);
  return { openings: p.openings, grid: p.grid, leaks: p.leaks };
}

function voxelizePlate(s: ImportSpec, checkPorts: boolean) {
  const scale = unitScale(s.units);
  const meshes = s.parts.map((p) => p.mesh);
  const bb = meshBox(meshes, scale);
  const ext = Math.max(...bb.map(([l, h]) => h - l));
  if (!(ext > 0)) throw new Error("importPlate: empty geometry");
  const hs = typeof s.cellSize === "number" ? [s.cellSize, s.cellSize, s.cellSize] : s.cellSize;
  const minCells = s.minCells ?? 3, tol = 1e-7 * ext;
  const stubCells = s.stubCells ?? 8;
  if (checkPorts && s.ports.filter((p) => p.kind === "inlet").length === 0) throw new Error("importPlate: no inlet port");
  if (checkPorts && s.ports.filter((p) => p.kind === "outlet").length === 0) throw new Error("importPlate: no outlet port");
  // Stub length per side (the longest port's on that side).
  const stub = SIDES.map((sd) => Math.max(0, ...s.ports.filter((p) => p.side === sd).map((p) => p.extend ?? 10e-3)));
  const planes: number[] = [];
  const faces = [0, 1, 2].map((a) => {
    const pl = featurePlanes(meshes, a, scale, tol);
    planes.push(pl.length);
    const segs = planeSegments(pl, bb[a]![0], bb[a]![1], hs[a]!, minCells, s.mergeGap ?? 0.1 * hs[a]!);
    const lo = stub[2 * a]!, hi = stub[2 * a + 1]!;
    if (lo > 0) segs.unshift({ length: lo, n: stubCells, cluster: "end", beta: 1.5 });
    if (hi > 0) segs.push({ length: hi, n: stubCells, cluster: "start", beta: 1.5 });
    return axisFaces(segs, bb[a]![0] - lo);
  });
  const grid = new Grid3(faces[0]!, faces[1]!, faces[2]!);
  if (grid.n > (s.maxCells ?? 4e6)) throw new Error(`importPlate: ${grid.n} cells exceeds maxCells; raise cellSize`);
  const bgId = s.materials.length;
  const mat = new Uint8Array(grid.n).fill(bgId);
  const leaks: Record<string, number> = {}, counts: Record<string, number> = {};
  for (const part of s.parts) {
    if (part.material < 0 || part.material >= s.materials.length) throw new Error(`importPlate: part ${part.name} has no material ${part.material}`);
    const { inside, leaks: lk } = voxelizeMesh(grid, part.mesh, scale);
    leaks[part.name] = lk;
    let n = 0;
    for (let c = 0; c < grid.n; c++) if (inside[c]) { mat[c] = part.material; n++; }
    counts[part.name] = n;
  }
  const fl = s.fluidMaterial;
  // The plate-boundary layer per side: the first cell layer inside the parts' box.
  const N = [grid.nx, grid.ny, grid.nz], C = [grid.xc, grid.yc, grid.zc];
  const layerOf = (sd: FlowSide) => {
    const [a, , , hi] = sideAxes(sd);
    const c = C[a]!;
    if (!hi) { let i = 0; while (c[i]! < bb[a]![0]) i++; return i; }
    let i = N[a]! - 1; while (c[i]! > bb[a]![1]) i--; return i;
  };
  const openings: Opening[] = [];
  for (const sd of SIDES) openings.push(...findOpenings(grid, (c) => mat[c] === fl, sd, layerOf(sd)));
  return { scale, meshes, bb, grid, mat, bgId, fl, N, C, layerOf, openings, planes, leaks, counts };
}

/** Build the conjugate problem from meshes: grid, materials per cell, ports and heaters. */
export function importPlate(s: ImportSpec): ImportedPlate {
  const { scale, meshes, bb, grid, mat, bgId, fl, N, C, layerOf, openings, planes, leaks, counts } = voxelizePlate(s, true);
  const ports: ImportedPlate["ports"] = [];
  const used = new Set<Opening>();
  for (const ps of s.ports) {
    const cand = openings.filter((o) => o.side === ps.side);
    if (!cand.length) throw new Error(`importPlate: port ${ps.name ?? ps.side}: no coolant opening on side ${ps.side}`);
    let o = cand[0]!;
    if (cand.length > 1) {
      if (!ps.near) throw new Error(`importPlate: port ${ps.name ?? ps.side}: side ${ps.side} has ${cand.length} openings; give 'near'`);
      const [u, v] = [ps.near[0] * scale, ps.near[1] * scale];
      o = cand.reduce((best, c) => (Math.hypot(c.centroid[0] - u, c.centroid[1] - v) < Math.hypot(best.centroid[0] - u, best.centroid[1] - v) ? c : best));
    }
    if (used.has(o)) throw new Error(`importPlate: two ports on the same opening (${ps.side})`);
    used.add(o);
    // Extrude the opening through the stub to the domain side.
    const [a, b1, b2, hi] = sideAxes(ps.side);
    const L0 = layerOf(ps.side), end = hi ? N[a]! - 1 : 0;
    for (const [r, q] of o.cells)
      for (let l = L0; l !== end; ) {
        l += hi ? 1 : -1;
        const ijk = [0, 0, 0]; ijk[a] = l; ijk[b1] = r; ijk[b2] = q;
        mat[grid.idx(ijk[0]!, ijk[1]!, ijk[2]!)] = fl;
      }
    let velocity: number | undefined;
    if (ps.kind === "inlet") {
      if (!(ps.flowRate! > 0)) throw new Error(`importPlate: inlet ${ps.name ?? ps.side} needs flowRate > 0`);
      velocity = ps.flowRate! / o.area;
    }
    ports.push({ spec: ps, opening: o, velocity });
  }
  // Ports sharing a side must not have overlapping rects (patches are rects on the side).
  for (let i = 0; i < ports.length; i++)
    for (let j = i + 1; j < ports.length; j++) {
      const A = ports[i]!, B = ports[j]!;
      if (A.spec.side !== B.spec.side) continue;
      const r = A.opening.rect, t = B.opening.rect;
      if (r[0] < t[1] && t[0] < r[1] && r[2] < t[3] && t[2] < r[3]) throw new Error(`importPlate: ports ${A.spec.name ?? i} and ${B.spec.name ?? j} have overlapping bounding rects on ${A.spec.side}`);
    }
  // Cut-cell walls: true wall distances where curved or oblique surfaces cut the cells.
  const cc = s.cutCells === false ? undefined : cutCellWalls(grid, (c) => mat[c] === fl, meshes, scale);
  const cut = s.cutCells === "apertures" ? plateApertures(grid, mat, fl, meshes, s.parts.map((p) => p.material === fl), scale) : undefined;
  if (cut)
    for (const pt of ports) {
      // The inflow is the velocity times the open area of the port's faces (flow cells in its rect).
      if (pt.spec.kind !== "inlet") continue;
      const [a, b1, b2, hi] = sideAxes(pt.spec.side);
      const r = pt.opening.rect, D = [grid.dx, grid.dy, grid.dz];
      const [d0, d1] = a === 0 ? [grid.nx + 1, grid.ny] : a === 1 ? [grid.nx, grid.ny + 1] : [grid.nx, grid.ny];
      let A = 0;
      for (let q = 0; q < N[b2]!; q++)
        for (let rr = 0; rr < N[b1]!; rr++) {
          const u = C[b1]![rr]!, v = C[b2]![q]!;
          if (u < r[0] || u > r[1] || v < r[2] || v > r[3]) continue;
          const ijk = [0, 0, 0]; ijk[a] = hi ? N[a]! - 1 : 0; ijk[b1] = rr; ijk[b2] = q;
          if (!cut.fluid[grid.idx(ijk[0]!, ijk[1]!, ijk[2]!)]) continue;
          ijk[a] = hi ? N[a]! : 0;
          A += cut.apert[a][ijk[0]! + d0 * (ijk[1]! + d1 * ijk[2]!)]! * D[b1]![rr]! * D[b2]![q]!;
        }
      pt.velocity = pt.spec.flowRate! / A;
    }
  const flowBoundaries: FlowPatch[] = ports.map((pt, i) =>
    pt.spec.kind === "inlet"
      ? { name: pt.spec.name ?? `inlet${i}`, side: pt.spec.side, kind: "inlet" as const, velocity: pt.velocity!, rect: pt.opening.rect }
      : { name: pt.spec.name ?? `outlet${i}`, side: pt.spec.side, kind: "outlet" as const, p: pt.spec.p ?? 0, rect: pt.opening.rect },
  );
  // Heaters: flux over the domain-side faces in the footprint; refuse footprints touching coolant.
  const heaterPatches: BoundaryPatch[] = s.heaters.map((h, i) => {
    const [a, b1, b2, hi] = sideAxes(h.side);
    const r = h.rect ? ([h.rect[0] * scale, h.rect[1] * scale, h.rect[2] * scale, h.rect[3] * scale] as const) : ([bb[b1]![0], bb[b1]![1], bb[b2]![0], bb[b2]![1]] as const);
    const D = [grid.dx, grid.dy, grid.dz];
    let area = 0;
    for (let q = 0; q < N[b2]!; q++)
      for (let rr = 0; rr < N[b1]!; rr++) {
        const u = C[b1]![rr]!, v = C[b2]![q]!;
        if (u < r[0] || u > r[1] || v < r[2] || v > r[3]) continue;
        const ijk = [0, 0, 0]; ijk[a] = hi ? N[a]! - 1 : 0; ijk[b1] = rr; ijk[b2] = q;
        const m = mat[grid.idx(ijk[0]!, ijk[1]!, ijk[2]!)]!;
        if (m === fl) throw new Error(`importPlate: heater ${h.name ?? i} footprint touches coolant`);
        if (m !== bgId) area += D[b1]![rr]! * D[b2]![q]!;
      }
    if (area === 0) throw new Error(`importPlate: heater ${h.name ?? i} covers no solid face`);
    // Faces on background cells in the rect get no flux: the patch value is a function of position.
    const q0 = h.power / area;
    const q = (x: number, y: number, z: number) => {
      const pos = [x, y, z];
      const ijk = [0, 0, 0];
      ijk[a] = hi ? N[a]! - 1 : 0;
      ijk[b1] = Grid3.range(C[b1]!, pos[b1]!, pos[b1]!)[0];
      ijk[b2] = Grid3.range(C[b2]!, pos[b2]!, pos[b2]!)[0];
      return mat[grid.idx(ijk[0]!, ijk[1]!, ijk[2]!)] === bgId ? 0 : q0;
    };
    return { name: h.name ?? `heater${i}`, side: h.side, kind: "flux" as const, q, rect: r };
  });
  const kF = s.coolant.k;
  const materials = s.materials.map((m, i) => (i === fl ? { name: s.coolant.name, k: typeof kF === "number" ? kF : kF(s.Tin) } : m));
  return {
    grid, mat, fluidMaterial: fl, coolant: s.coolant,
    materials: [...materials, s.background ?? { name: "air (surroundings)", k: 0.026 }],
    contacts: s.contacts,
    flowBoundaries, thermalBoundaries: heaterPatches, Tin: s.Tin,
    wallDist: cc && cc.cut > 0 ? cc.wallDist : undefined,
    cut,
    box: [bb[0]![0], bb[0]![1], bb[1]![0], bb[1]![1], bb[2]![0], bb[2]![1]],
    openings, ports, heaterPatches,
    power: s.heaters.reduce((t, h) => t + h.power, 0),
    flowRate: ports.reduce((t, p) => t + (p.spec.kind === "inlet" ? p.spec.flowRate! : 0), 0),
    diagnostics: { planes: planes as [number, number, number], leaks, cells: counts, unusedOpenings: openings.length - used.size, wallLinks: cc ? { links: cc.links, cut: cc.cut, missing: cc.missing } : undefined },
  };
}

/** Cut-cell apertures of an imported plate: layered parts (the last part containing a point decides),
 *  coolant where that part is the coolant material. Port stubs lie outside every mesh: their coolant
 *  cells are whole flow cells, and faces between two flow cells of which one is a stub are open. */
function plateApertures(grid: Grid3, mat: Uint8Array, fl: number, meshes: readonly Mesh[], partFluid: boolean[], scale: number): ChtProblem["cut"] {
  const ca = cutCellApertures(grid, () => true, meshes, scale, 8, 0.02, partFluid);
  const stub = new Uint8Array(grid.n);
  for (let c = 0; c < grid.n; c++)
    if (mat[c] === fl && ca.vfrac[c] === 0) { stub[c] = 1; ca.vfrac[c] = 1; ca.fluid[c] = 1; }
  const { nx, ny, nz } = grid, N = [nx, ny, nz];
  for (let a = 0; a < 3; a++) {
    const [d0, d1] = a === 0 ? [nx + 1, ny] : a === 1 ? [nx, ny + 1] : [nx, ny];
    const ap = ca.apert[a];
    for (let f = 0; f < ap.length; f++) {
      const i = f % d0, j = Math.floor(f / d0) % d1, k = Math.floor(f / (d0 * d1));
      const ijk = [i, j, k], t = ijk[a]!;
      const cU = t < N[a]! ? grid.idx(i, j, k) : -1;
      ijk[a] = t - 1;
      const cL = t > 0 ? grid.idx(ijk[0]!, ijk[1]!, ijk[2]!) : -1;
      const flowL = cL < 0 || ca.fluid[cL] === 1, flowU = cU < 0 || ca.fluid[cU] === 1;
      if (flowL && flowU && ((cL >= 0 && stub[cL]) || (cU >= 0 && stub[cU]))) ap[f] = 1;
    }
  }
  return { fluid: ca.fluid, apert: ca.apert, vfrac: ca.vfrac };
}

export interface ImportedMetrics {
  /** Area-averaged pressure over each inlet minus the outlet pressure (first outlet), Pa. */
  dp: number;
  heaterMax: number;
  heaterMean: number;
  /** (heaterMax - Tin) / power, K/W. */
  resistance: number;
  outletBulk: number;
  /** Volumetric flow out of each outlet port, m^3/s. */
  outletFlow: number[];
}

/** Design outputs of an imported plate from a solved flow (face velocities, cell pressure) and T. */
export function importedMetrics(p: ImportedPlate, vel: readonly Float64Array[], pres: Float64Array, T: Float64Array): ImportedMetrics {
  const g = p.grid, N = [g.nx, g.ny, g.nz], D = [g.dx, g.dy, g.dz], C = [g.xc, g.yc, g.zc];
  const sideCell = (side: FlowSide, r: number, q: number) => {
    const [a, b1, b2, hi] = sideAxes(side);
    const ijk = [0, 0, 0]; ijk[a] = hi ? N[a]! - 1 : 0; ijk[b1] = r; ijk[b2] = q;
    return { c: g.idx(ijk[0]!, ijk[1]!, ijk[2]!), dA: D[b1]![r]! * D[b2]![q]!, ijk, a, hi };
  };
  let pin = 0, ain = 0;
  const outletFlow: number[] = [];
  let pout = 0;
  for (const pt of p.ports) {
    if (pt.spec.kind === "inlet") {
      for (const [r, q] of pt.opening.cells) { const { c, dA } = sideCell(pt.spec.side, r, q); pin += pres[c]! * dA; ain += dA; }
    } else {
      if (!outletFlow.length) pout = pt.spec.p ?? 0;
      let Q = 0;
      for (const [r, q] of pt.opening.cells) {
        const { dA, ijk, a, hi } = sideCell(pt.spec.side, r, q);
        const f = [...ijk]; f[a] = hi ? N[a]! : 0;
        const nf = [g.nx + (a === 0 ? 1 : 0), g.ny + (a === 1 ? 1 : 0)];
        const v = vel[a]![f[0]! + nf[0]! * (f[1]! + nf[1]! * f[2]!)]!;
        Q += (hi ? v : -v) * dA;
      }
      outletFlow.push(Q);
    }
  }
  let hMax = -Infinity, hSum = 0, hA = 0;
  for (const h of p.heaterPatches) {
    const [a, b1, b2, hi] = sideAxes(h.side);
    const r = h.rect!;
    for (let q = 0; q < N[b2]!; q++)
      for (let rr = 0; rr < N[b1]!; rr++) {
        const u = C[b1]![rr]!, v = C[b2]![q]!;
        if (u < r[0] || u > r[1] || v < r[2] || v > r[3]) continue;
        const ijk = [0, 0, 0]; ijk[a] = hi ? N[a]! - 1 : 0; ijk[b1] = rr; ijk[b2] = q;
        const c = g.idx(ijk[0]!, ijk[1]!, ijk[2]!);
        if (p.mat[c] === p.materials.length - 1) continue;
        const t = T[c]!, dA = D[b1]![rr]! * D[b2]![q]!;
        hMax = Math.max(hMax, t); hSum += t * dA; hA += dA;
      }
  }
  const outletBulk = p.Tin + p.power / (p.coolant.rho * p.coolant.cp * p.flowRate);
  return { dp: pin / ain - pout, heaterMax: hMax, heaterMean: hSum / hA, resistance: (hMax - p.Tin) / p.power, outletBulk, outletFlow };
}

// ---------------------------------------------------------------------------------------------
// Mesh builders, for tests and for writing simple geometry to STL.

/** A closed box mesh, outward normals: [x0, x1, y0, y1, z0, z1]. */
export function boxMesh(b: readonly [number, number, number, number, number, number]): Mesh {
  const [x0, x1, y0, y1, z0, z1] = b;
  const v = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
  const f = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]];
  const idx: number[] = [];
  for (const [a, b2, c, d] of f) idx.push(a!, b2!, c!, a!, c!, d!);
  return { positions: new Float32Array(v.flat()), indices: new Uint32Array(idx) };
}

/** Several meshes as one (shells kept separate: overlapping boxes form a union by winding). */
export function mergeMeshes(ms: readonly Mesh[]): Mesh {
  const pos: number[] = [], idx: number[] = [];
  for (const m of ms) {
    const base = pos.length / 3;
    pos.push(...m.positions);
    for (const i of m.indices) idx.push(base + i);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

/** A closed cylinder along `axis` (0 x, 1 y, 2 z) from `a` to `b`, centre (c1, c2) in the other two
 *  axes in order, radius r, `n` facets. */
export function cylinderMesh(axis: number, a: number, b: number, c1: number, c2: number, r: number, n: number): Mesh {
  const [t1, t2] = axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1];
  const pos: number[] = [], idx: number[] = [];
  const put = (s: number, u: number, v: number) => { const p = [0, 0, 0]; p[axis] = s; p[t1] = u; p[t2] = v; pos.push(...p); };
  for (const s of [a, b]) { put(s, c1, c2); for (let i = 0; i < n; i++) put(s, c1 + r * Math.cos((2 * Math.PI * i) / n), c2 + r * Math.sin((2 * Math.PI * i) / n)); }
  const A = 0, B = n + 1;
  for (let i = 0; i < n; i++) {
    const i1 = 1 + i, i2 = 1 + ((i + 1) % n);
    idx.push(A, i2, i1, B, B + i1, B + i2, i1, i2, B + i2, i1, B + i2, B + i1);
  }
  return orientOutward({ positions: new Float32Array(pos), indices: new Uint32Array(idx) });
}

/** Signed volume of a closed mesh (positive for outward normals), in mesh units cubed. */
export function signedVolume(m: Mesh): number {
  const p = m.positions, ix = m.indices;
  let v = 0;
  for (let t = 0; t < ix.length; t += 3) {
    const a = 3 * ix[t]!, b = 3 * ix[t + 1]!, c = 3 * ix[t + 2]!;
    v += p[a]! * (p[b + 1]! * p[c + 2]! - p[b + 2]! * p[c + 1]!) - p[a + 1]! * (p[b]! * p[c + 2]! - p[b + 2]! * p[c]!) + p[a + 2]! * (p[b]! * p[c + 1]! - p[b + 1]! * p[c]!);
  }
  return v / 6;
}

/** The mesh with its triangles flipped if its normals point inward. */
export function orientOutward(m: Mesh): Mesh {
  if (signedVolume(m) >= 0) return m;
  const idx = new Uint32Array(m.indices);
  for (let t = 0; t < idx.length; t += 3) { const x = idx[t + 1]!; idx[t + 1] = idx[t + 2]!; idx[t + 2] = x; }
  return { positions: m.positions, indices: idx };
}
