// Pressure solve for Solver3D: multigrid-preconditioned conjugate gradient on the cell-centred
// operator of geometry.ts (`PoissonLevel`), entirely on the GPU, with every axis periodic.
//
// Why not webgpu-compute-kit's GridPoissonSolver: it treats the box faces as Dirichlet/closed and
// has no periodic axis, and a periodic pipe (the canonical turbulence validation, and the periodic
// disc cell of the EHD stage) needs one. This is the same method (MGPCG; McAdams et al. 2010) in a
// compact form: red-black Gauss-Seidel smoothing (symmetric order, so the V-cycle is a symmetric
// preconditioner), piecewise-constant transfers, semi-coarsening for anisotropic cells, and the
// singular (all-Neumann) system kept consistent by removing the mean of b, x and z over the
// unknowns. Convergence: ||r||_2 <= tol * ||b||_2, tested on the GPU; once converged, the rest of
// the encoded iterations are no-ops. A candidate to upstream into the kit as a `periodic` option.
//
// Dispatch economy (in Node/Dawn a dispatch costs ~10 us of CPU, so a solver made of many tiny
// dispatches is CPU-bound well past a million cells): the CG dot products are fused (one
// grid-stride pass accumulates r.z, sum r, r.r and sum z; one single-workgroup pass finishes them
// and does the CG scalar logic), A d is fused with d.Ad, the residual is fused into the
// restriction, and the coarsest level is solved by one single-workgroup dispatch. One CG
// iteration is 6 + (levels - 1) * (4 * preSmooth + 2) + 1 dispatches.

import { createStorageBuffer, defineKernel, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import type { PoissonLevel } from "./geometry.js";

const WG = 256;
/** Grid-stride reductions use at most this many workgroups (their partials fit one finishing workgroup's loop). */
const MAX_GROUPS = 2048;

export const SC = { RZ: 0, PAP: 2, SUMZ: 3, RR: 4, BB: 5, SUMB: 6, CONV: 7, ITER: 8, BETA: 9, RR0: 10, SUMX: 11, COUNT: 16 } as const;

const LEVEL = uniformStruct([
  ["nx", "u32"],
  ["ny", "u32"],
  ["nz", "u32"],
  ["n", "u32"],
  ["color", "u32"],
  ["cx", "u32"],
  ["cy", "u32"],
  ["cz", "u32"],
  ["onx", "u32"],
  ["ony", "u32"],
  ["onz", "u32"],
  ["on", "u32"],
  ["groups", "u32"],
  ["sweeps", "u32"],
  ["invChildren", "f32"],
  ["invUnknowns", "f32"],
  ["tol2", "f32"],
  ["bxy", "f32"],
  ["bz", "f32"],
] as const);

type LevelField = "nx" | "ny" | "nz" | "n" | "color" | "cx" | "cy" | "cz" | "onx" | "ony" | "onz" | "on" | "groups" | "sweeps" | "invChildren" | "invUnknowns" | "tol2" | "bxy" | "bz";

const L_BINDING = { L: { uniform: LEVEL, structName: "LevelParams" } } as const;

const INDEX = /* wgsl */ `
fn wrapc(a: i32, n: u32) -> u32 { let m = i32(n); return u32(((a % m) + m) % m); }
fn at(i: i32, j: i32, k: i32) -> u32 { return wrapc(i, L.nx) + L.nx * (wrapc(j, L.ny) + L.ny * wrapc(k, L.nz)); }
fn ijk(c: u32) -> vec3i { return vec3i(i32(c % L.nx), i32((c / L.nx) % L.ny), i32(c / (L.nx * L.ny))); }`;

// Coefficient accessors. "dense": coef is array<vec4f> (beta of the lower x/y/z faces, diag).
// "mask": coef is the flow's u32 mask (face bits 2/4/8 = lower x/y/z face open; geometry.MASK) and
// every open face has beta L.bxy (x, y) or L.bz (z) -- the fine level, at a quarter of the bytes.
const ACCESS_DENSE = /* wgsl */ `
fn bxAt(c: u32) -> f32 { return coef[c].x; }
fn byAt(c: u32) -> f32 { return coef[c].y; }
fn bzAt(c: u32) -> f32 { return coef[c].z; }
fn diagAt(c: u32) -> f32 { return coef[c].w; }`;
const ACCESS_MASK = /* wgsl */ `
fn bxAt(c: u32) -> f32 { return select(0.0, L.bxy, (coef[c] & 2u) != 0u); }
fn byAt(c: u32) -> f32 { return select(0.0, L.bxy, (coef[c] & 4u) != 0u); }
// Open z: the inflow face (bit 64) is closed; the outlet face (the ghost layer's, bit 128) couples to
// p = 0 at the ghost centre -- a Dirichlet term on the diagonal, no off-diagonal coupling.
fn bzAt(c: u32) -> f32 { return select(0.0, L.bz, (coef[c] & 8u) != 0u && (coef[c] & 192u) == 0u); }
fn diagAt(c: u32) -> f32 {
  let p = ijk(c);
  if ((coef[c] & 1u) == 0u) { return 0.0; }
  let up = coef[at(p.x, p.y, p.z + 1)];
  let dirichlet = select(0.0, L.bz, (up & 136u) == 136u);
  return bxAt(c) + byAt(c) + bzAt(c) + bxAt(at(p.x + 1, p.y, p.z)) + byAt(at(p.x, p.y + 1, p.z)) + bzAt(at(p.x, p.y, p.z + 1)) + dirichlet;
}`;

const OFFSUM = /* wgsl */ `
// Off-diagonal part: sum over the six faces of beta * x_nb.
fn offsum(p: vec3i, c: u32) -> f32 {
  let e = at(p.x + 1, p.y, p.z);
  let n = at(p.x, p.y + 1, p.z);
  let t = at(p.x, p.y, p.z + 1);
  return bxAt(c) * x[at(p.x - 1, p.y, p.z)] + bxAt(e) * x[e]
       + byAt(c) * x[at(p.x, p.y - 1, p.z)] + byAt(n) * x[n]
       + bzAt(c) * x[at(p.x, p.y, p.z - 1)] + bzAt(t) * x[t];
}`;

/** Workgroup tree sum of a vec4. */
const TREE = /* wgsl */ `
var<workgroup> red: array<vec4f, ${WG}>;
var<workgroup> wgConv: f32;
fn treeSum(lidx: u32, v: vec4f) -> vec4f {
  red[lidx] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lidx < s) { red[lidx] = red[lidx] + red[lidx + s]; }
    workgroupBarrier();
  }
  return red[0];
}`;

/** r = b - A x and z = 0 (CG init). */
export const RESIDUAL_INIT = {
  label: "solver3d/poisson/residual-init",
  workgroupSize: WG,
  bindings: {
    ...L_BINDING,
    coef: { storage: "array<vec4f>" },
    x: { storage: "array<f32>" },
    b: { storage: "array<f32>" },
    r: { storage: "array<f32>", access: "read_write" },
    z: { storage: "array<f32>", access: "read_write" },
  },
  preamble: INDEX + ACCESS_DENSE + OFFSUM,
  body: /* wgsl */ `
if (index >= L.n) { return; }
z[index] = 0.0;
let dg = diagAt(index);
if (dg <= 0.0) { r[index] = 0.0; return; }
r[index] = b[index] - (dg * x[index] - offsum(ijk(index), index));`,
} as const;

/** q = A d over a grid stride (x is bound to d), with the partial sums of d.q per workgroup. */
export const APPLY_DOT = {
  label: "solver3d/poisson/apply-dot",
  workgroupSize: WG,
  bindings: {
    ...L_BINDING,
    coef: { storage: "array<vec4f>" },
    x: { storage: "array<f32>" },
    sc: { storage: "array<f32>" },
    q: { storage: "array<f32>", access: "read_write" },
    partials: { storage: "array<vec4f>", access: "read_write" },
  },
  preamble: INDEX + ACCESS_DENSE + OFFSUM + TREE,
  body: /* wgsl */ `
if (lid.x == 0u) { wgConv = sc[${SC.CONV}]; }
if (workgroupUniformLoad(&wgConv) > 0.5) { return; }
var acc = 0.0;
for (var c = wid.x * ${WG}u + lid.x; c < L.n; c += L.groups * ${WG}u) {
  let dg = diagAt(c);
  var v = 0.0;
  if (dg > 0.0) { v = dg * x[c] - offsum(ijk(c), c); }
  q[c] = v;
  acc += x[c] * v;
}
let s = treeSum(lid.x, vec4f(acc, 0.0, 0.0, 0.0));
if (lid.x == 0u) { partials[wid.x] = s; }`,
} as const;

/** Partial sums per workgroup of (r.z, sum r, r.r, sum z) -- or, with color 1, of (sum b, b.b,
 * sum x over the unknowns, 0) for the init (r bound to b, z to x). */
export const DOTS = {
  label: "solver3d/poisson/dots",
  workgroupSize: WG,
  bindings: {
    ...L_BINDING,
    coef: { storage: "array<vec4f>" },
    r: { storage: "array<f32>" },
    z: { storage: "array<f32>" },
    sc: { storage: "array<f32>" },
    partials: { storage: "array<vec4f>", access: "read_write" },
  },
  preamble: INDEX + ACCESS_DENSE + TREE,
  body: /* wgsl */ `
if (lid.x == 0u) { wgConv = select(sc[${SC.CONV}], 0.0, L.color == 1u); }
if (workgroupUniformLoad(&wgConv) > 0.5) { return; }
var acc = vec4f(0.0);
for (var c = wid.x * ${WG}u + lid.x; c < L.n; c += L.groups * ${WG}u) {
  let a = r[c];
  let b = z[c];
  if (L.color == 1u) {
    let known = diagAt(c) > 0.0;
    acc += vec4f(select(0.0, a, known), select(0.0, a * a, known), select(0.0, b, known), 0.0);
  } else {
    acc += vec4f(a * b, a, a * a, b);
  }
}
let s = treeSum(lid.x, acc);
if (lid.x == 0u) { partials[wid.x] = s; }`,
} as const;

/** One workgroup: sums the partials and runs the CG's scalar logic. color: 0 init statistics,
 * 1 after the first preconditioning, 2 the step length's d.Ad, 3 after an iteration's
 * preconditioning. */
export const CONTROL = {
  label: "solver3d/poisson/control",
  workgroupSize: WG,
  bindings: { ...L_BINDING, partials: { storage: "array<vec4f>" }, sc: { storage: "array<f32>", access: "read_write" } },
  preamble: TREE,
  body: /* wgsl */ `
var acc = vec4f(0.0);
for (var g = lid.x; g < L.groups; g += ${WG}u) { acc += partials[g]; }
let S = treeSum(lid.x, acc);
if (lid.x != 0u) { return; }
let inv = L.invUnknowns;
switch (L.color) {
  case 0u: {
    sc[${SC.SUMB}] = S.x;
    sc[${SC.BB}] = max(S.y - S.x * S.x * inv, 0.0);
    sc[${SC.SUMX}] = S.z;
    sc[${SC.CONV}] = 0.0;
  }
  case 1u: {
    sc[${SC.SUMZ}] = S.w;
    sc[${SC.RZ}] = S.x - S.w * inv * S.y;
    sc[${SC.RR}] = S.z;
    sc[${SC.RR0}] = S.z;
    sc[${SC.ITER}] = 0.0;
    sc[${SC.BETA}] = 0.0;
    sc[${SC.CONV}] = select(0.0, 1.0, S.z <= L.tol2 * sc[${SC.BB}] || S.z <= 0.0);
  }
  case 2u: {
    if (sc[${SC.CONV}] < 0.5) { sc[${SC.PAP}] = S.x; }
  }
  default: {
    if (sc[${SC.CONV}] < 0.5) {
      sc[${SC.ITER}] += 1.0;
      let rzNew = S.x - S.w * inv * S.y;
      let rz = sc[${SC.RZ}];
      sc[${SC.SUMZ}] = S.w;
      sc[${SC.BETA}] = select(0.0, rzNew / rz, rz != 0.0);
      sc[${SC.RZ}] = rzNew;
      sc[${SC.RR}] = S.z;
      if (S.z <= L.tol2 * sc[${SC.BB}] || rzNew <= 0.0) { sc[${SC.CONV}] = 1.0; }
    }
  }
}`,
} as const;

/** b -= mean b and x -= mean x on the unknowns; b = 0 elsewhere. */
export const REMOVE_MEANS = {
  label: "solver3d/poisson/remove-means",
  workgroupSize: WG,
  bindings: { ...L_BINDING, coef: { storage: "array<vec4f>" }, sc: { storage: "array<f32>" }, b: { storage: "array<f32>", access: "read_write" }, x: { storage: "array<f32>", access: "read_write" } },
  preamble: INDEX + ACCESS_DENSE,
  body: /* wgsl */ `
if (index >= L.n) { return; }
if (diagAt(index) <= 0.0) { b[index] = 0.0; return; }
b[index] -= sc[${SC.SUMB}] * L.invUnknowns;
x[index] -= sc[${SC.SUMX}] * L.invUnknowns;`,
} as const;

/** One red-black Gauss-Seidel half-sweep (cells with (i+j+k)%2 == color), in place. */
export const SMOOTH = {
  label: "solver3d/poisson/smooth",
  workgroupSize: WG,
  bindings: { ...L_BINDING, sc: { storage: "array<f32>" }, coef: { storage: "array<vec4f>" }, b: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  preamble: INDEX + ACCESS_DENSE + OFFSUM,
  body: /* wgsl */ `
if (sc[7] > 0.5) { return; }
if (index >= L.n) { return; }
let p = ijk(index);
if (u32(p.x + p.y + p.z) % 2u != L.color) { return; }
let dg = diagAt(index);
if (dg <= 0.0) { return; }
x[index] = (b[index] + offsum(p, index)) / dg;`,
} as const;

/** The coarsest level's solve in one workgroup: `sweeps` red-black sweeps, then as many in the
 * reverse colour order (symmetric), from x = 0. */
export const COARSE_SOLVE = {
  label: "solver3d/poisson/coarse-solve",
  workgroupSize: WG,
  bindings: { ...L_BINDING, sc: { storage: "array<f32>" }, coef: { storage: "array<vec4f>" }, b: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  preamble: INDEX + ACCESS_DENSE + OFFSUM + `\nvar<workgroup> wgConv: f32;`,
  body: /* wgsl */ `
if (lid.x == 0u) { wgConv = sc[7]; }
if (workgroupUniformLoad(&wgConv) > 0.5) { return; }
for (var s = 0u; s < 2u * L.sweeps; s++) {
  for (var h = 0u; h < 2u; h++) {
    let color = select(h, 1u - h, s >= L.sweeps);
    for (var c = lid.x; c < L.n; c += ${WG}u) {
      let p = ijk(c);
      let dg = diagAt(c);
      if (u32(p.x + p.y + p.z) % 2u == color && dg > 0.0) { x[c] = (b[c] + offsum(p, c)) / dg; }
    }
    storageBarrier();
    workgroupBarrier();
  }
}`,
} as const;

/** Coarse b = mean over the children of the fine residual b - A x (computed here); coarse x = 0.
 * L is the fine level, L.o* the coarse one; dispatched over the coarse cells. */
export const RESTRICT = {
  label: "solver3d/poisson/restrict",
  workgroupSize: WG,
  bindings: {
    ...L_BINDING,
    sc: { storage: "array<f32>" },
    coef: { storage: "array<vec4f>" },
    x: { storage: "array<f32>" },
    b: { storage: "array<f32>" },
    bc: { storage: "array<f32>", access: "read_write" },
    xc: { storage: "array<f32>", access: "read_write" },
  },
  preamble: INDEX + ACCESS_DENSE + OFFSUM,
  body: /* wgsl */ `
if (sc[7] > 0.5) { return; }
if (index >= L.on) { return; }
let I = index % L.onx;
let J = (index / L.onx) % L.ony;
let K = index / (L.onx * L.ony);
var s = 0.0;
for (var kk = 0u; kk < L.cz; kk++) {
  for (var jj = 0u; jj < L.cy; jj++) {
    for (var ii = 0u; ii < L.cx; ii++) {
      let p = vec3i(i32(I * L.cx + ii), i32(J * L.cy + jj), i32(K * L.cz + kk));
      let c = u32(p.x) + L.nx * (u32(p.y) + L.ny * u32(p.z));
      let dg = diagAt(c);
      if (dg > 0.0) { s += b[c] - (dg * x[c] - offsum(p, c)); }
    }
  }
}
bc[index] = s * L.invChildren;
xc[index] = 0.0;`,
} as const;

/** Fine x += coarse x (injection). L is the fine level, L.o* the coarse one. */
export const PROLONG = {
  label: "solver3d/poisson/prolong",
  workgroupSize: WG,
  bindings: { ...L_BINDING, sc: { storage: "array<f32>" }, coef: { storage: "array<vec4f>" }, xc: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  preamble: INDEX + ACCESS_DENSE,
  body: /* wgsl */ `
if (sc[7] > 0.5) { return; }
if (index >= L.n) { return; }
if (diagAt(index) <= 0.0) { return; }
let p = ijk(index);
let I = u32(p.x) / L.cx;
let J = u32(p.y) / L.cy;
let K = u32(p.z) / L.cz;
x[index] += xc[I + L.onx * (J + L.ony * K)];`,
} as const;

/** x += alpha d; r -= alpha q; z = 0. */
export const UPDATE_XR = {
  label: "solver3d/poisson/update-xr",
  workgroupSize: WG,
  bindings: {
    ...L_BINDING,
    sc: { storage: "array<f32>" },
    d: { storage: "array<f32>" },
    q: { storage: "array<f32>" },
    x: { storage: "array<f32>", access: "read_write" },
    r: { storage: "array<f32>", access: "read_write" },
    z: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
if (index >= L.n) { return; }
if (sc[${SC.CONV}] > 0.5) { return; }
let pap = sc[${SC.PAP}];
let alpha = select(0.0, sc[${SC.RZ}] / pap, pap > 0.0);
x[index] += alpha * d[index];
r[index] -= alpha * q[index];
z[index] = 0.0;`,
} as const;

/** d = (z - mean z) + beta d on the unknowns (color 1: beta = 0, seeding d). */
export const UPDATE_D = {
  label: "solver3d/poisson/update-d",
  workgroupSize: WG,
  bindings: { ...L_BINDING, coef: { storage: "array<vec4f>" }, sc: { storage: "array<f32>" }, z: { storage: "array<f32>" }, d: { storage: "array<f32>", access: "read_write" } },
  preamble: INDEX + ACCESS_DENSE,
  body: /* wgsl */ `
if (index >= L.n) { return; }
if (sc[${SC.CONV}] > 0.5) { return; }
if (diagAt(index) <= 0.0) { d[index] = 0.0; return; }
let zm = z[index] - sc[${SC.SUMZ}] * L.invUnknowns;
d[index] = select(zm + sc[${SC.BETA}] * d[index], zm, L.color == 1u);`,
} as const;

/** The same kernel reading the fine level's coefficients from the flow mask (see ACCESS_MASK). */
export function maskVariant<T extends { label: string; bindings: Record<string, unknown>; preamble?: string }>(spec: T): T {
  if (!spec.preamble?.includes(ACCESS_DENSE)) return spec;
  return {
    ...spec,
    label: `${spec.label}#mask`,
    bindings: { ...spec.bindings, coef: { storage: "array<u32>" } },
    preamble: spec.preamble.replace(ACCESS_DENSE, ACCESS_MASK),
  };
}

export const POISSON_KERNELS = [RESIDUAL_INIT, APPLY_DOT, DOTS, CONTROL, REMOVE_MEANS, SMOOTH, COARSE_SOLVE, RESTRICT, PROLONG, UPDATE_XR, UPDATE_D] as const;

export interface PeriodicPoissonOptions {
  tol: number;
  maxIter: number;
  preSmooth: number;
  coarsestSweeps: number;
}

interface GpuLevel {
  dims: [number, number, number];
  n: number;
  coef: GPUBuffer;
  /** rhs and solution of the V-cycle at this level (level 0: the CG's r and z). */
  b: GPUBuffer;
  x: GPUBuffer;
  smooth: [BoundSpecKernel, BoundSpecKernel];
  /** Restriction into the next coarser level and prolongation from it (absent on the coarsest). */
  restrict?: BoundSpecKernel;
  prolong?: BoundSpecKernel;
  /** The coarsest level's solve. */
  solve?: BoundSpecKernel;
}

type Bound = Record<
  "initDots" | "controlInit" | "removeMeans" | "residualInit" | "dots" | "controlFirst" | "seedD" | "applyDot" | "controlPap" | "updateXR" | "controlIter" | "updateD",
  BoundSpecKernel
>;

/** Solves A x = b for the caller's `x` (warm start) and `b` (overwritten: its mean is removed). */
export class PeriodicPoisson {
  readonly scalars: GPUBuffer;
  readonly levels: GpuLevel[];
  readonly unknowns: number;
  /** The CG vectors, for tests. */
  readonly vectors: { r: GPUBuffer; z: GPUBuffer; d: GPUBuffer; q: GPUBuffer };
  private readonly groups: number;
  private readonly owned: GPUBuffer[] = [];
  private readonly k: Bound;

  constructor(
    device: GPUDevice,
    hierarchy: PoissonLevel[],
    x: GPUBuffer,
    b: GPUBuffer,
    readonly options: PeriodicPoissonOptions,
    /** The fine level's coefficients as the flow mask (bits 2/4/8: lower x/y/z face open) with
     * beta = 1/h^2 and 1/hz^2: a quarter of the bytes per read. Must match hierarchy[0]. */
    fineMask?: { mask: GPUBuffer; h: number; hz: number },
  ) {
    const fine = hierarchy[0]!;
    const n0 = fine.dims[0] * fine.dims[1] * fine.dims[2];
    this.unknowns = fine.unknowns;
    this.groups = Math.min(MAX_GROUPS, Math.ceil(n0 / WG));
    const buf = (bytes: number, label: string) => {
      const g = createStorageBuffer(device, Math.max(16, bytes), 0, label);
      this.owned.push(g);
      return g;
    };
    this.scalars = buf(4 * SC.COUNT, "poisson/scalars");
    const r = buf(4 * n0, "poisson/r");
    const z = buf(4 * n0, "poisson/z");
    const d = buf(4 * n0, "poisson/d");
    const q = buf(4 * n0, "poisson/q");
    this.vectors = { r, z, d, q };
    const partials = buf(16 * MAX_GROUPS, "poisson/partials");

    const K = new Map(POISSON_KERNELS.map((s) => [s.label.split("/").pop()!, defineKernel(device, s as never)]));
    const KM = new Map(POISSON_KERNELS.map((s) => [s.label.split("/").pop()!, defineKernel(device, maskVariant(s) as never)]));
    const kSmooth = defineKernel(device, SMOOTH);
    const bxy = fineMask ? 1 / (fineMask.h * fineMask.h) : 0;
    const bzz = fineMask ? 1 / (fineMask.hz * fineMask.hz) : 0;
    const uniform = (vals: Partial<Record<LevelField, number>>, dims: [number, number, number]) => {
      const u = kSmooth.createUniform("L", {
        nx: dims[0], ny: dims[1], nz: dims[2], n: dims[0] * dims[1] * dims[2], color: 0, cx: 1, cy: 1, cz: 1, onx: 1, ony: 1, onz: 1, on: 1,
        groups: this.groups, sweeps: options.coarsestSweeps,
        // A non-singular system (a Dirichlet outlet) keeps its means: invUnknowns = 0 disables every
        // mean removal (b, x, z) and the r.z correction.
        invChildren: 1, invUnknowns: fine.singular ? 1 / Math.max(1, fine.unknowns) : 0, tol2: options.tol * options.tol, bxy, bz: bzz,
        ...vals,
      });
      this.owned.push(u);
      return u;
    };
    // Kernels whose coef is level 0's use the mask variant when there's a fine mask.
    const bind = (name: string, res: Record<string, GPUBuffer>, label: string, level0 = false) =>
      (level0 && fineMask ? KM : K).get(name)!.bind(res as never, label) as BoundSpecKernel;

    this.levels = hierarchy.map((lv, l) => {
      const n = lv.dims[0] * lv.dims[1] * lv.dims[2];
      let coef: GPUBuffer;
      if (l === 0 && fineMask) {
        coef = fineMask.mask;
      } else {
        coef = buf(lv.coef.byteLength, `poisson/coef${l}`);
        device.queue.writeBuffer(coef, 0, lv.coef as Float32Array<ArrayBuffer>);
      }
      const bL = l === 0 ? r : buf(4 * n, `poisson/b${l}`);
      const xL = l === 0 ? z : buf(4 * n, `poisson/x${l}`);
      const U = [uniform({ color: 0 }, lv.dims), uniform({ color: 1 }, lv.dims)];
      const level: GpuLevel = {
        dims: lv.dims,
        n,
        coef,
        b: bL,
        x: xL,
        smooth: [0, 1].map((c) => bind("smooth", { L: U[c]!, sc: this.scalars, coef, b: bL, x: xL }, `poisson/smooth${l}.${c}`, l === 0)) as [BoundSpecKernel, BoundSpecKernel],
      };
      if (l === hierarchy.length - 1) level.solve = bind("coarse-solve", { L: U[0]!, sc: this.scalars, coef, b: bL, x: xL }, `poisson/coarse-solve${l}`, l === 0);
      return level;
    });
    for (let l = 0; l + 1 < this.levels.length; l++) {
      const F = this.levels[l]!;
      const C = this.levels[l + 1]!;
      const fac = hierarchy[l + 1]!.factor;
      const u = uniform({ cx: fac[0], cy: fac[1], cz: fac[2], onx: C.dims[0], ony: C.dims[1], onz: C.dims[2], on: C.n, invChildren: 1 / (fac[0] * fac[1] * fac[2]) }, F.dims);
      F.restrict = bind("restrict", { L: u, sc: this.scalars, coef: F.coef, x: F.x, b: F.b, bc: C.b, xc: C.x }, `poisson/restrict${l}`, l === 0);
      F.prolong = bind("prolong", { L: u, sc: this.scalars, coef: F.coef, xc: C.x, x: F.x }, `poisson/prolong${l}`, l === 0);
    }

    const L0 = this.levels[0]!;
    const sc = this.scalars;
    const [u0, u1, u2, u3] = [0, 1, 2, 3].map((color) => uniform({ color }, fine.dims)) as [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer];
    this.k = {
      initDots: bind("dots", { L: u1, coef: L0.coef, r: b, z: x, sc, partials }, "poisson/init-dots", true),
      controlInit: bind("control", { L: u0, partials, sc }, "poisson/control-init"),
      removeMeans: bind("remove-means", { L: u0, coef: L0.coef, sc, b, x }, "poisson/remove-means", true),
      residualInit: bind("residual-init", { L: u0, coef: L0.coef, x, b, r, z }, "poisson/residual-init", true),
      dots: bind("dots", { L: u0, coef: L0.coef, r, z, sc, partials }, "poisson/dots", true),
      controlFirst: bind("control", { L: u1, partials, sc }, "poisson/control-first"),
      seedD: bind("update-d", { L: u1, coef: L0.coef, sc, z, d }, "poisson/seed-d", true),
      applyDot: bind("apply-dot", { L: u0, coef: L0.coef, x: d, sc, q, partials }, "poisson/apply-dot", true),
      controlPap: bind("control", { L: u2, partials, sc }, "poisson/control-pap"),
      updateXR: bind("update-xr", { L: u0, sc, d, q, x, r, z }, "poisson/update-xr"),
      controlIter: bind("control", { L: u3, partials, sc }, "poisson/control-iter"),
      updateD: bind("update-d", { L: u0, coef: L0.coef, sc, z, d }, "poisson/update-d", true),
    };
  }

  /** Bytes of GPU memory this solver allocated. */
  get bytes(): number {
    return this.owned.reduce((s, b) => s + b.size, 0);
  }

  /** Dispatches per CG iteration (for cost models). */
  get dispatchesPerIteration(): number {
    return 6 + (this.levels.length - 1) * (4 * this.options.preSmooth + 2) + 1;
  }

  private vcycle(pass: GPUComputePassEncoder, l: number): void {
    const L = this.levels[l]!;
    if (L.solve) {
      L.solve.run(pass, 1);
      return;
    }
    const nu = this.options.preSmooth;
    for (let s = 0; s < nu; s++) {
      L.smooth[0].runLinear(pass, L.n);
      L.smooth[1].runLinear(pass, L.n);
    }
    L.restrict!.runLinear(pass, this.levels[l + 1]!.n);
    this.vcycle(pass, l + 1);
    L.prolong!.runLinear(pass, L.n);
    for (let s = 0; s < nu; s++) {
      L.smooth[1].runLinear(pass, L.n);
      L.smooth[0].runLinear(pass, L.n);
    }
  }

  /** Encodes one solve into `pass`. */
  encode(pass: GPUComputePassEncoder, maxIter = this.options.maxIter): void {
    const k = this.k;
    const n = this.levels[0]!.n;
    const g = this.groups;
    k.initDots.run(pass, g);
    k.controlInit.run(pass, 1);
    k.removeMeans.runLinear(pass, n);
    k.residualInit.runLinear(pass, n); // r = b - A x, z = 0
    this.vcycle(pass, 0);
    k.dots.run(pass, g);
    k.controlFirst.run(pass, 1);
    k.seedD.runLinear(pass, n);
    for (let it = 0; it < maxIter; it++) {
      k.applyDot.run(pass, g);
      k.controlPap.run(pass, 1);
      k.updateXR.runLinear(pass, n);
      this.vcycle(pass, 0);
      k.dots.run(pass, g);
      k.controlIter.run(pass, 1);
      k.updateD.runLinear(pass, n);
    }
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
