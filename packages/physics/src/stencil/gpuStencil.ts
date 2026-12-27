// Generic 7-point linear solver on the GPU (f32): multigrid (aggregation, as mg.ts) as a
// preconditioner for CG (symmetric) or BiCGStab (advective, non-symmetric), with point red-black or
// z-line red-black Gauss-Seidel smoothing.
//
// Storage per level: two vec4f per cell, A = (w, e, s, n) and B = (b, t, diag, 0) -- the coefficients
// to the six neighbours (positive, subtracted: row = diag x_P - sum a_nb x_nb) and the diagonal.
// Level 0 is uploaded from an mg.ts Level (with or without advection); coarse levels are uploaded
// from the CPU hierarchy too (built once per assembly: energy and conduction) -- see gpuSimplec.ts for
// the pressure equation, whose coarse levels are rebuilt on the GPU.
//
// The solver is a building block for f64 iterative refinement: solve(rhs) returns an approximate
// correction; the caller recomputes the exact residual in f64 and calls again.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct, type BoundSpecKernel } from "webgpu-compute-kit";
import { fillDiag, type Level } from "./mg.js";

/** createStorageBuffer, but throws when `bytes` exceeds the device's buffer or storage-binding limit.
 *  WebGPU reports that as an uncaptured error and hands back an invalid buffer, after which every
 *  submission silently does nothing (a solver then "converges" on its initial residuals). Request the
 *  device with raiseLimits ["maxBufferSize", "maxStorageBufferBindingSize"] for large grids. */
export function checkedStorageBuffer(device: GPUDevice, bytes: number): GPUBuffer {
  const lim = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  if (bytes > lim) throw new Error(`GPU buffer of ${(bytes / 2 ** 20).toFixed(0)} MiB exceeds the device limit (${(lim / 2 ** 20).toFixed(0)} MiB): request the device with raiseLimits ["maxBufferSize", "maxStorageBufferBindingSize"]`);
  return createStorageBuffer(device, bytes);
}


const WG = 256;
const MAX_GROUPS = 1024;

export const S = { RHO: 0, ALPHA: 1, OMEGA: 2, BETA: 3, RR: 4, BB: 5, TOL2: 6, CONV: 7, ITER: 8, RZ: 9, T0: 10, T1: 11, COUNT: 16 } as const;

export const LV = uniformStruct([
  ["nx", "u32"], ["ny", "u32"], ["nz", "u32"], ["n", "u32"],
  ["color", "u32"], ["fx", "u32"], ["fy", "u32"], ["fz", "u32"],
  ["cnx", "u32"], ["cny", "u32"], ["cnz", "u32"], ["cn", "u32"],
  ["groups", "u32"], ["per", "u32"],
] as const);
/** per: periodic axes of the level (bit 0 x, 1 y, 2 z; Level.periodic): the wrap neighbours of the
 *  boundary cells are coupled through the boundary coefficient (fine level only). */
export type LvValues = Record<"nx" | "ny" | "nz" | "n" | "color" | "fx" | "fy" | "fz" | "cnx" | "cny" | "cnz" | "cn" | "groups" | "per", number>;
const L_BIND = { L: { uniform: LV, structName: "Lv" } } as const;

/** Off-diagonal sum for cell c with coefficient buffers ca (w,e,s,n), cb (b,t,diag,_). */
const OFFSUM = /* wgsl */ `
fn offsum(c: u32) -> f32 {
  let nxy = L.nx * L.ny;
  let i = c % L.nx; let j = (c / L.nx) % L.ny; let k = c / nxy;
  let a = ca[c]; let bq = cb[c];
  var s = 0.0;
  if (i > 0u) { s += a.x * x[c - 1u]; } else if ((L.per & 1u) != 0u) { s += a.x * x[c + L.nx - 1u]; }
  if (i + 1u < L.nx) { s += a.y * x[c + 1u]; } else if ((L.per & 1u) != 0u) { s += a.y * x[c + 1u - L.nx]; }
  if (j > 0u) { s += a.z * x[c - L.nx]; } else if ((L.per & 2u) != 0u) { s += a.z * x[c + nxy - L.nx]; }
  if (j + 1u < L.ny) { s += a.w * x[c + L.nx]; } else if ((L.per & 2u) != 0u) { s += a.w * x[c + L.nx - nxy]; }
  if (k > 0u) { s += bq.x * x[c - nxy]; } else if ((L.per & 4u) != 0u) { s += bq.x * x[c + nxy * (L.nz - 1u)]; }
  if (k + 1u < L.nz) { s += bq.y * x[c + nxy]; } else if ((L.per & 4u) != 0u) { s += bq.y * x[c - nxy * (L.nz - 1u)]; }
  return s;
}`;

const TREE = /* wgsl */ `
var<workgroup> red: array<vec4f, ${WG}>;
var<workgroup> wgConv: f32;
fn treeSum(li: u32, v: vec4f) -> vec4f {
  red[li] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) { red[li] = red[li] + red[li + s]; }
    workgroupBarrier();
  }
  return red[0];
}`;
const CONV = `if (sc[${S.CONV}] != 0.0) { return; }`;
const CONV_UNIFORM = `if (li == 0u) { wgConv = sc[${S.CONV}]; }\nif (workgroupUniformLoad(&wgConv) != 0.0) { return; }`;

const COEF = { ca: { storage: "array<vec4f>" }, cb: { storage: "array<vec4f>" } } as const;

const SMOOTH = {
  label: "stencil/smooth-rb",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, ...COEF, b: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  preamble: OFFSUM,
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
let i = index % L.nx; let j = (index / L.nx) % L.ny; let k = index / (L.nx * L.ny);
if (((i + j + k) & 1u) != L.color) { return; }
let d = cb[index].z;
if (d > 0.0) { x[index] = (b[index] + offsum(index)) / d; }`,
} as const;

/** Red-black z-line Gauss-Seidel: one thread per (i, j) column of colour (i + j) & 1; Thomas along z. */
const SMOOTH_ZLINE = {
  label: "stencil/smooth-zline",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, sc: { storage: "array<f32>" }, ...COEF, b: { storage: "array<f32>" },
    x: { storage: "array<f32>", access: "read_write" }, cp: { storage: "array<f32>", access: "read_write" }, dp: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
${CONV}
let nxy = L.nx * L.ny;
if (index >= nxy) { return; }
let i = index % L.nx; let j = index / L.nx;
if (((i + j) & 1u) != L.color) { return; }
// Forward sweep: rows -a_b x[k-1] + d x[k] - a_t x[k+1] = b + in-plane neighbours.
for (var k = 0u; k < L.nz; k++) {
  let c = index + nxy * k;
  let a = ca[c]; let bq = cb[c];
  var s = b[c];
  if (i > 0u) { s += a.x * x[c - 1u]; } else if ((L.per & 1u) != 0u) { s += a.x * x[c + L.nx - 1u]; }
  if (i + 1u < L.nx) { s += a.y * x[c + 1u]; } else if ((L.per & 1u) != 0u) { s += a.y * x[c + 1u - L.nx]; }
  if (j > 0u) { s += a.z * x[c - L.nx]; } else if ((L.per & 2u) != 0u) { s += a.z * x[c + nxy - L.nx]; }
  if (j + 1u < L.ny) { s += a.w * x[c + L.nx]; } else if ((L.per & 2u) != 0u) { s += a.w * x[c + L.nx - nxy]; }
  // A periodic z wrap is lagged (the line solve is not cyclic).
  if ((L.per & 4u) != 0u && L.nz > 1u) { if (k == 0u) { s += bq.x * x[c + nxy * (L.nz - 1u)]; } if (k + 1u == L.nz) { s += bq.y * x[c - nxy * (L.nz - 1u)]; } }
  let lo = select(0.0, bq.x, k > 0u);
  let up = select(0.0, bq.y, k + 1u < L.nz);
  var den = bq.z;
  var num = s;
  if (k > 0u) { den -= lo * cp[c - nxy]; num += lo * dp[c - nxy]; }
  if (den == 0.0) { cp[c] = 0.0; dp[c] = x[c]; continue; }
  cp[c] = up / den;
  dp[c] = num / den;
}
var v = 0.0;
for (var kk = 0u; kk < L.nz; kk++) {
  let k = L.nz - 1u - kk;
  let c = index + nxy * k;
  if (k + 1u < L.nz) { v = dp[c] + cp[c] * v; } else { v = dp[c]; }
  x[c] = v;
}`,
} as const;

const RESTRICT = {
  label: "stencil/restrict",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, sc: { storage: "array<f32>" }, ...COEF, b: { storage: "array<f32>" }, x: { storage: "array<f32>" },
    bc: { storage: "array<f32>", access: "read_write" }, xc: { storage: "array<f32>", access: "read_write" },
  },
  preamble: OFFSUM,
  body: /* wgsl */ `
${CONV}
if (index >= L.cn) { return; }
let I = index % L.cnx; let J = (index / L.cnx) % L.cny; let K = index / (L.cnx * L.cny);
var s = 0.0;
for (var kk = 0u; kk < L.fz; kk++) {
  let k = K * L.fz + kk; if (k >= L.nz) { break; }
  for (var jj = 0u; jj < L.fy; jj++) {
    let j = J * L.fy + jj; if (j >= L.ny) { break; }
    for (var ii = 0u; ii < L.fx; ii++) {
      let i = I * L.fx + ii; if (i >= L.nx) { break; }
      let c = i + L.nx * (j + L.ny * k);
      s += b[c] - cb[c].z * x[c] + offsum(c);
    }
  }
}
bc[index] = s;
xc[index] = 0.0;`,
} as const;

const PROLONG = {
  label: "stencil/prolong",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, xc: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
let i = index % L.nx; let j = (index / L.nx) % L.ny; let k = index / (L.nx * L.ny);
x[index] += xc[i / L.fx + L.cnx * (j / L.fy + L.cny * (k / L.fz))];`,
} as const;

/** q = A x, with partial sums of (y.q, q.q) for a vector y (BiCGStab: r0.v, and t.t / t.s). */
const APPLY_DOT = {
  label: "stencil/apply-dot",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, sc: { storage: "array<f32>" }, ...COEF, x: { storage: "array<f32>" }, y: { storage: "array<f32>" }, y2: { storage: "array<f32>" },
    q: { storage: "array<f32>", access: "read_write" }, partials: { storage: "array<vec4f>", access: "read_write" },
  },
  preamble: OFFSUM + TREE,
  body: /* wgsl */ `
${CONV_UNIFORM}
var acc = vec4f(0.0);
for (var c = gid.x; c < L.n; c += L.groups * ${WG}u) {
  let v = cb[c].z * x[c] - offsum(c);
  q[c] = v;
  acc += vec4f(y[c] * v, v * v, y2[c] * v, 0.0);
}
let t = treeSum(li, acc);
if (li == 0u) { partials[wid.x] = t; }`,
} as const;

/** Partial sums of (a.b, a.a, a.c). */
const DOT3 = {
  label: "stencil/dot3",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, a: { storage: "array<f32>" }, bv: { storage: "array<f32>" }, cv: { storage: "array<f32>" }, partials: { storage: "array<vec4f>", access: "read_write" } },
  preamble: TREE,
  body: /* wgsl */ `
${CONV_UNIFORM}
var acc = vec4f(0.0);
for (var c = gid.x; c < L.n; c += L.groups * ${WG}u) { acc += vec4f(a[c] * bv[c], a[c] * a[c], a[c] * cv[c], 0.0); }
let t = treeSum(li, acc);
if (li == 0u) { partials[wid.x] = t; }`,
} as const;

/**
 * Single-workgroup scalar steps. Modes (BiCGStab): 0 init (rho = r0.r, bb = r.r), 1 alpha = rho / r0.v,
 * 2 omega = t.s / t.t, 3 after x/r update: rr = r.r, rhoNew = r0.r, beta, convergence.
 * CG modes: 10 init (rz, bb), 11 alpha = rz / d.q, 12 rr, beta = rzNew / rz, convergence.
 */
const FINISH = {
  label: "stencil/finish",
  workgroupSize: WG,
  bindings: { ...L_BIND, mode: { uniform: "vec4u" }, sc: { storage: "array<f32>", access: "read_write" }, partials: { storage: "array<vec4f>" } },
  preamble: TREE,
  body: /* wgsl */ `
${CONV_UNIFORM}
var acc = vec4f(0.0);
for (var g = li; g < L.groups; g += ${WG}u) { acc += partials[g]; }
let t = treeSum(li, acc);
if (li != 0u) { return; }
switch (mode.x) {
  case 0u: { sc[${S.RHO}] = t.x; sc[${S.BB}] = t.y; sc[${S.RR}] = t.y; }
  case 1u: { sc[${S.ALPHA}] = select(0.0, sc[${S.RHO}] / t.x, t.x != 0.0); }
  case 2u: { sc[${S.OMEGA}] = select(0.0, t.x / t.y, t.y != 0.0); }
  case 3u: {
    sc[${S.RR}] = t.y;
    sc[${S.ITER}] += 1.0;
    let rhoNew = t.x;
    sc[${S.BETA}] = select(0.0, (rhoNew / sc[${S.RHO}]) * (sc[${S.ALPHA}] / sc[${S.OMEGA}]), sc[${S.RHO}] != 0.0 && sc[${S.OMEGA}] != 0.0);
    sc[${S.RHO}] = rhoNew;
    if (t.y <= sc[${S.TOL2}] * sc[${S.BB}] || sc[${S.OMEGA}] == 0.0) { sc[${S.CONV}] = 1.0; }
  }
  case 10u: { sc[${S.RZ}] = t.x; sc[${S.BB}] = t.y; sc[${S.RR}] = t.y; }
  case 11u: { sc[${S.ALPHA}] = select(0.0, sc[${S.RZ}] / t.x, t.x != 0.0); }
  case 12u: {
    sc[${S.RR}] = t.y;
    sc[${S.ITER}] += 1.0;
    sc[${S.BETA}] = select(0.0, t.x / sc[${S.RZ}], sc[${S.RZ}] != 0.0);
    sc[${S.RZ}] = t.x;
    if (t.y <= sc[${S.TOL2}] * sc[${S.BB}]) { sc[${S.CONV}] = 1.0; }
  }
  default: {}
}`,
} as const;

/** Generic axpy-style updates selected by mode (all n-length). */
const UPDATE = {
  label: "stencil/update",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, mode: { uniform: "vec4u" }, sc: { storage: "array<f32>" },
    u0: { storage: "array<f32>" }, u1: { storage: "array<f32>" }, u2: { storage: "array<f32>" },
    o0: { storage: "array<f32>", access: "read_write" }, o1: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
switch (mode.x) {
  // BiCGStab p = r + beta (p - omega v):            u0 = r, u1 = v; o0 = p
  case 0u: { o0[index] = u0[index] + sc[${S.BETA}] * (o0[index] - sc[${S.OMEGA}] * u1[index]); }
  // s = r - alpha v (written into r):              u1 = v; o0 = r
  case 1u: { o0[index] = o0[index] - sc[${S.ALPHA}] * u1[index]; }
  // x += alpha ph + omega sh; r = s - omega t:      u0 = ph, u1 = sh, u2 = t; o0 = x, o1 = r(s)
  case 2u: { o0[index] += sc[${S.ALPHA}] * u0[index] + sc[${S.OMEGA}] * u1[index]; o1[index] = o1[index] - sc[${S.OMEGA}] * u2[index]; }
  // copy: o0 = u0
  case 3u: { o0[index] = u0[index]; }
  // CG: x += alpha d, r -= alpha q:                 u0 = d, u1 = q; o0 = x, o1 = r
  case 4u: { o0[index] += sc[${S.ALPHA}] * u0[index]; o1[index] -= sc[${S.ALPHA}] * u1[index]; }
  // CG: d = z + beta d:                             u0 = z; o0 = d
  case 5u: { o0[index] = u0[index] + sc[${S.BETA}] * o0[index]; }
  default: {}
}`,
} as const;

const CLEAR = {
  label: "stencil/clear",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, t: { storage: "array<f32>", access: "read_write" } },
  body: `${CONV}\nif (index >= L.n) { return; }\nt[index] = 0.0;`,
} as const;

export interface GpuStencilOptions {
  smoother?: "rbgs" | "zline";
  sweeps?: number;
  coarseSweeps?: number;
  batch?: number;
  maxIter?: number;
}

/** Packs a level into the two-vec4 layout. */
export function packLevel(L: Level): { a: Float32Array<ArrayBuffer>; b: Float32Array<ArrayBuffer> } {
  const { nx, ny, nz } = L;
  const n = nx * ny * nz;
  const a = new Float32Array(4 * n), b = new Float32Array(4 * n);
  const fx = L.fx, fy = L.fy, fz = L.fz;
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        const xl = i + (nx + 1) * (j + ny * k), yl = i + nx * (j + (ny + 1) * k), zl = c;
        let xh = xl + 1, yh = yl + nx, zh = zl + nx * ny;
        // Periodic axes (Level.periodic): the wrap face is the one at index 0.
        const [px, py, pz] = L.periodic ?? [false, false, false];
        if (px && i === nx - 1) xh = (nx + 1) * (j + ny * k);
        if (py && j === ny - 1) yh = i + nx * (ny + 1) * k;
        if (pz && k === nz - 1) zh = i + nx * j;
        // Lower neighbour: g + max(F, 0); upper: g + max(-F, 0).
        a[4 * c] = i > 0 || px ? L.gx[xl]! + (fx ? Math.max(fx[xl]!, 0) : 0) : 0;
        a[4 * c + 1] = i < nx - 1 || px ? L.gx[xh]! + (fx ? Math.max(-fx[xh]!, 0) : 0) : 0;
        a[4 * c + 2] = j > 0 || py ? L.gy[yl]! + (fy ? Math.max(fy[yl]!, 0) : 0) : 0;
        a[4 * c + 3] = j < ny - 1 || py ? L.gy[yh]! + (fy ? Math.max(-fy[yh]!, 0) : 0) : 0;
        b[4 * c] = k > 0 || pz ? L.gz[zl]! + (fz ? Math.max(fz[zl]!, 0) : 0) : 0;
        b[4 * c + 1] = k < nz - 1 || pz ? L.gz[zh]! + (fz ? Math.max(-fz[zh]!, 0) : 0) : 0;
        b[4 * c + 2] = L.diag[c]!;
      }
  return { a, b };
}

/** Inverse of `packLevel`: per-face conductance g and advection F from the two rows' coefficients
 *  (lower row's upper coefficient g + max(-F, 0), upper row's lower one g + max(F, 0)), and the rest
 *  of the diagonal as cell-local terms (Level.sp: outflow, sources, relaxation, penalties -- the k-omega
 *  rows this serves have no boundary conductances). For refreshing a CPU coarse hierarchy from a fine
 *  level assembled on the GPU. */
export function unpackLevel(a: Float32Array, b: Float32Array, nx: number, ny: number, nz: number): Level {
  const n = nx * ny * nz, nxy = nx * ny;
  const L: Level = {
    nx, ny, nz,
    gx: new Float64Array((nx + 1) * ny * nz), gy: new Float64Array(nx * (ny + 1) * nz), gz: new Float64Array(nx * ny * (nz + 1)),
    fx: new Float64Array((nx + 1) * ny * nz), fy: new Float64Array(nx * (ny + 1) * nz), fz: new Float64Array(nx * ny * (nz + 1)),
    gb: new Float64Array(n), sp: new Float64Array(n), diag: new Float64Array(n),
  };
  const face = (g: Float64Array, F: Float64Array, f: number, up: number, lo: number) => {
    g[f] = Math.min(up, lo);
    F[f] = up - lo;
  };
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        if (i > 0) face(L.gx, L.fx!, i + (nx + 1) * (j + ny * k), a[4 * c]!, a[4 * (c - 1) + 1]!);
        if (j > 0) face(L.gy, L.fy!, i + nx * (j + (ny + 1) * k), a[4 * c + 2]!, a[4 * (c - nx) + 3]!);
        if (k > 0) face(L.gz, L.fz!, c, b[4 * c]!, b[4 * (c - nxy) + 1]!);
      }
  fillDiag(L); // diag from the faces alone (gb = 0)
  for (let c = 0; c < n; c++) {
    const d = b[4 * c + 2]!;
    L.sp![c] = Math.max(d - L.diag[c]!, 0);
    L.diag[c] = d;
  }
  return L;
}

export class GpuStencilSolver {
  readonly levels: Level[];
  readonly n: number;
  private readonly device: GPUDevice;
  private readonly opts: Required<GpuStencilOptions>;
  readonly sc: GPUBuffer;
  /** Right side (r) and solution (x) of the outer Krylov solve. */
  readonly r: GPUBuffer;
  readonly x: GPUBuffer;
  private readonly bicgInit: (pass: GPUComputePassEncoder) => void;
  private readonly bicgIter: (pass: GPUComputePassEncoder) => void;
  private readonly cgInit: (pass: GPUComputePassEncoder) => void;
  private readonly cgIter: (pass: GPUComputePassEncoder) => void;
  /** Coefficient buffers per level (pairs a, b): a caller may rewrite level 0 between solves. */
  readonly coef: { a: GPUBuffer; b: GPUBuffer }[];

  constructor(device: GPUDevice, levels: Level[], opts: GpuStencilOptions = {}) {
    this.device = device;
    this.levels = levels;
    this.opts = { smoother: opts.smoother ?? "rbgs", sweeps: opts.sweeps ?? 2, coarseSweeps: opts.coarseSweeps ?? 8, batch: opts.batch ?? 8, maxIter: opts.maxIter ?? 500 };
    const L0 = levels[0]!;
    const n = (this.n = L0.nx * L0.ny * L0.nz);
    const groups = Math.min(MAX_GROUPS, Math.ceil(n / WG));
    const buf = (len: number) => checkedStorageBuffer(device, Math.max(16, len * 4));
    this.sc = buf(S.COUNT);
    const partials = createStorageBuffer(device, groups * 16);
    // Krylov vectors.
    const [r, r0, p, v, s_, t, ph, sh, x] = Array.from({ length: 9 }, () => buf(n)) as GPUBuffer[] as [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer];
    void s_;
    this.r = r;
    this.x = x;
    // Multigrid buffers: level-0 right side and unknown are bound per use (pb = p or s, z = ph or sh).
    this.coef = levels.map((L) => {
      const { a, b } = packLevel(L);
      const ga = checkedStorageBuffer(device, a.byteLength), gb = checkedStorageBuffer(device, b.byteLength);
      device.queue.writeBuffer(ga, 0, a);
      device.queue.writeBuffer(gb, 0, b);
      return { a: ga, b: gb };
    });
    const sizes = levels.map((L) => L.nx * L.ny * L.nz);
    const xs = levels.map((_, l) => (l === 0 ? null : buf(sizes[l]!)));
    const bs = levels.map((_, l) => (l === 0 ? null : buf(sizes[l]!)));
    const maxN = Math.max(...sizes);
    const cpB = buf(maxN), dpB = buf(maxN);

    const kSmooth = defineKernel(device, SMOOTH);
    const kZline = defineKernel(device, SMOOTH_ZLINE);
    const kRestrict = defineKernel(device, RESTRICT);
    const kProlong = defineKernel(device, PROLONG);
    const kApply = defineKernel(device, APPLY_DOT);
    const kDot = defineKernel(device, DOT3);
    const kFinish = defineKernel(device, FINISH);
    const kUpd = defineKernel(device, UPDATE);
    const kClear = defineKernel(device, CLEAR);

    const f = (m?: Int32Array) => (m && m.length > 1 && m[1] === 0 ? 2 : 1);
    const lv = (l: number, color: number): LvValues => {
      const L = levels[l]!, C = levels[l + 1];
      return {
        nx: L.nx, ny: L.ny, nz: L.nz, n: sizes[l]!, color,
        fx: C ? f(L.mapX) : 1, fy: C ? f(L.mapY) : 1, fz: C ? f(L.mapZ) : 1,
        cnx: C?.nx ?? 1, cny: C?.ny ?? 1, cnz: C?.nz ?? 1, cn: C ? C.nx * C.ny * C.nz : 1, groups,
        per: l === 0 && L.periodic ? (L.periodic[0] ? 1 : 0) | (L.periodic[1] ? 2 : 0) | (L.periodic[2] ? 4 : 0) : 0,
      };
    };
    const uni = levels.map((_, l) => [kSmooth.createUniform("L", lv(l, 0)), kSmooth.createUniform("L", lv(l, 1))] as const);
    const modeBuf = (m: number) => {
      const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(u, 0, new Uint32Array([m, 0, 0, 0]));
      return u;
    };
    const lin = (k: BoundSpecKernel, pass: GPUComputePassEncoder, count: number) => k.runLinear(pass, count);
    const last = levels.length - 1;

    // A V-cycle preconditioner z = M rhs, for a given (rhs, z) pair at level 0.
    const makeVcycle = (rhs0: GPUBuffer, z0: GPUBuffer, tag: string) => {
      const X = xs.map((b, l) => (l === 0 ? z0 : b!));
      const B = bs.map((b, l) => (l === 0 ? rhs0 : b!));
      const smooth = levels.map((L, l) =>
        [0, 1].map((color) =>
          this.opts.smoother === "zline" && L.nz > 1
            ? { k: kZline.bind({ L: uni[l]![color]!, sc: this.sc, ca: this.coef[l]!.a, cb: this.coef[l]!.b, b: B[l]!, x: X[l]!, cp: cpB, dp: dpB }, `zline ${tag} l${l}`), count: L.nx * L.ny }
            : { k: kSmooth.bind({ L: uni[l]![color]!, sc: this.sc, ca: this.coef[l]!.a, cb: this.coef[l]!.b, b: B[l]!, x: X[l]! }, `rb ${tag} l${l}`), count: sizes[l]! },
        ),
      );
      const restrict = levels.slice(0, -1).map((_, l) =>
        kRestrict.bind({ L: uni[l]![0], sc: this.sc, ca: this.coef[l]!.a, cb: this.coef[l]!.b, b: B[l]!, x: X[l]!, bc: B[l + 1]!, xc: X[l + 1]! }, `restrict ${tag} l${l}`));
      const prolong = levels.slice(0, -1).map((_, l) => kProlong.bind({ L: uni[l]![0], sc: this.sc, xc: X[l + 1]!, x: X[l]! }, `prolong ${tag} l${l}`));
      const clear = kClear.bind({ L: uni[0]![0], sc: this.sc, t: z0 }, `clear ${tag}`);
      return (pass: GPUComputePassEncoder) => {
        lin(clear, pass, sizes[0]!);
        for (let l = 0; l < last; l++) {
          for (let s = 0; s < this.opts.sweeps; s++) for (const c of [0, 1]) lin(smooth[l]![c]!.k, pass, smooth[l]![c]!.count);
          lin(restrict[l]!, pass, sizes[l + 1]!);
        }
        for (let s = 0; s < this.opts.coarseSweeps; s++) for (const c of [0, 1, 1, 0]) lin(smooth[last]![c]!.k, pass, smooth[last]![c]!.count);
        for (let l = last - 1; l >= 0; l--) {
          lin(prolong[l]!, pass, sizes[l]!);
          for (let s = 0; s < this.opts.sweeps; s++) for (const c of [1, 0]) lin(smooth[l]![c]!.k, pass, smooth[l]![c]!.count);
        }
      };
    };

    const L0u = uni[0]![0];
    const [m0, m1, m2, m3, m4, m5, m10, m11, m12] = [0, 1, 2, 3, 4, 5, 10, 11, 12].map(modeBuf) as GPUBuffer[];
    const fin = (m: GPUBuffer) => kFinish.bind({ L: L0u, mode: m, sc: this.sc, partials }, "finish");
    const upd = (m: GPUBuffer, u0: GPUBuffer | null, u1: GPUBuffer | null, u2: GPUBuffer | null, o0: GPUBuffer, o1: GPUBuffer | null, label: string) =>
      kUpd.bind({ L: L0u, mode: m, sc: this.sc, u0: u0 ?? dU0!, u1: u1 ?? dU1!, u2: u2 ?? dU2!, o0: o0 ?? dO0!, o1: o1 ?? dO1! }, label);
    // Unused bindings of an update mode get their own small buffers (WebGPU forbids aliasing a
    // writable binding with any other binding of the same buffer).
    const [dU0, dU1, dU2, dO0, dO1] = Array.from({ length: 5 }, () => buf(4));

    // ---- BiCGStab (right-preconditioned), x0 = 0, r = rhs.
    const vcP = makeVcycle(p, ph, "p");
    const vcS = makeVcycle(r, sh, "s"); // s lives in r after the alpha update
    const fin0 = fin(m0!), fin1 = fin(m1!), fin2 = fin(m2!), fin3 = fin(m3!);
    const dotInit = kDot.bind({ L: L0u, sc: this.sc, a: r, bv: r, cv: r, partials }, "dot r.r");
    const copyR0 = upd(m3!, r, null, null, r0, null, "r0 = r");
    const copyP = upd(m3!, r, null, null, p, null, "p = r");
    const applyV = kApply.bind({ L: L0u, sc: this.sc, ca: this.coef[0]!.a, cb: this.coef[0]!.b, x: ph, y: r0, y2: r0, q: v, partials }, "v = A ph");
    const sUpd = upd(m1!, null, v, null, r, null, "s = r - alpha v");
    const applyT = kApply.bind({ L: L0u, sc: this.sc, ca: this.coef[0]!.a, cb: this.coef[0]!.b, x: sh, y: r, y2: r, q: t, partials }, "t = A sh");
    const xrUpd = upd(m2!, ph, sh, t, x, r, "x, r update");
    const dotRho = kDot.bind({ L: L0u, sc: this.sc, a: r0, bv: r, cv: r, partials }, "r0.r");
    // t.t and t.s: apply-dot gives (y.q, q.q) = (s.t, t.t); finish mode 2 wants (t.s, t.t).
    const dotRR = kDot.bind({ L: L0u, sc: this.sc, a: r, bv: r0, cv: r, partials }, "r.r0, r.r");
    const pUpd = upd(m0!, r, v, null, p, null, "p update");
    this.bicgInit = (pass) => {
      dotInit.run(pass, groups);
      fin0.run(pass, 1);
      lin(copyR0, pass, n);
      lin(copyP, pass, n);
    };
    this.bicgIter = (pass) => {
      vcP(pass);
      applyV.run(pass, groups);
      fin1.run(pass, 1);
      lin(sUpd, pass, n);
      vcS(pass);
      applyT.run(pass, groups);
      fin2.run(pass, 1);
      lin(xrUpd, pass, n);
      dotRR.run(pass, groups); // (r.r0, r.r) -> finish 3 reads t.x as r0.r and t.y as r.r
      fin3.run(pass, 1);
      lin(pUpd, pass, n);
    };
    void dotRho;

    // ---- CG (symmetric), x0 = 0: z = M r, d = z.
    const vcR = makeVcycle(r, ph, "cg");
    const dotRZ = kDot.bind({ L: L0u, sc: this.sc, a: r, bv: ph, cv: r, partials }, "r.z, r.r");
    // (r.z, r.r) with a = z would be (z.r, z.z); bind a = r so t.x = r.z, t.y = r.r.
    const fin10 = fin(m10!), fin11 = fin(m11!), fin12 = fin(m12!);
    const copyD = upd(m3!, ph, null, null, p, null, "d = z");
    const applyQ = kApply.bind({ L: L0u, sc: this.sc, ca: this.coef[0]!.a, cb: this.coef[0]!.b, x: p, y: p, y2: p, q: v, partials }, "q = A d");
    const cgXr = upd(m4!, p, v, null, x, r, "x += a d, r -= a q");
    const cgD = upd(m5!, ph, null, null, p, null, "d = z + b d");
    this.cgInit = (pass) => {
      vcR(pass);
      dotRZ.run(pass, groups);
      fin10.run(pass, 1);
      lin(copyD, pass, n);
    };
    this.cgIter = (pass) => {
      applyQ.run(pass, groups);
      fin11.run(pass, 1);
      lin(cgXr, pass, n);
      vcR(pass);
      dotRZ.run(pass, groups);
      fin12.run(pass, 1);
      lin(cgD, pass, n);
    };
  }

  /** Rewrites level 0's coefficients (same structure) without rebuilding the hierarchy. */
  updateFine(L: Level): void {
    const { a, b } = packLevel(L);
    this.device.queue.writeBuffer(this.coef[0]!.a, 0, a);
    this.device.queue.writeBuffer(this.coef[0]!.b, 0, b);
  }

  /** Rewrites level l's coefficients (same structure). */
  updateLevel(l: number, L: Level): void {
    const { a, b } = packLevel(L);
    this.device.queue.writeBuffer(this.coef[l]!.a, 0, a);
    this.device.queue.writeBuffer(this.coef[l]!.b, 0, b);
  }

  private sc0: Map<number, GPUBuffer> = new Map();

  /**
   * Encodes a GPU-resident CG solve of A x = r (r already filled on the GPU, e.g. by a kernel) from
   * x = 0: at most `iters` iterations, those after convergence are no-ops. No CPU round trip, so
   * several solves can share one submission; `sc[ITER]` counts the iterations of the last one.
   */
  encodeCg(enc: GPUCommandEncoder, iters: number, tol: number): void {
    let sc0 = this.sc0.get(tol);
    if (!sc0) {
      sc0 = createStorageBuffer(this.device, S.COUNT * 4);
      const v = new Float32Array(S.COUNT);
      v[S.TOL2] = tol * tol;
      this.device.queue.writeBuffer(sc0, 0, v);
      this.sc0.set(tol, sc0);
    }
    enc.copyBufferToBuffer(sc0, 0, this.sc, 0, S.COUNT * 4);
    enc.clearBuffer(this.x);
    const pass = enc.beginComputePass();
    this.cgInit(pass);
    for (let i = 0; i < iters; i++) this.cgIter(pass);
    pass.end();
  }

  /** `encodeCg` for the non-symmetric operator: a GPU-resident BiCGStab solve of A x = r from x = 0. */
  encodeBicgstab(enc: GPUCommandEncoder, iters: number, tol: number): void {
    let sc0 = this.sc0.get(tol);
    if (!sc0) {
      sc0 = createStorageBuffer(this.device, S.COUNT * 4);
      const v = new Float32Array(S.COUNT);
      v[S.TOL2] = tol * tol;
      this.device.queue.writeBuffer(sc0, 0, v);
      this.sc0.set(tol, sc0);
    }
    enc.copyBufferToBuffer(sc0, 0, this.sc, 0, S.COUNT * 4);
    enc.clearBuffer(this.x);
    const pass = enc.beginComputePass();
    this.bicgInit(pass);
    for (let i = 0; i < iters; i++) this.bicgIter(pass);
    pass.end();
  }

  /** Solves A x = rhs from x = 0 to relative residual `tol` (recursive, f32). */
  async solve(rhs: Float32Array, method: "cg" | "bicgstab", tol: number): Promise<{ x: Float32Array; iterations: number; rel: number }> {
    const dev = this.device;
    dev.queue.writeBuffer(this.r, 0, rhs as Float32Array<ArrayBuffer>);
    dev.queue.writeBuffer(this.x, 0, new Float32Array(this.n));
    const sc0 = new Float32Array(S.COUNT);
    sc0[S.TOL2] = tol * tol;
    dev.queue.writeBuffer(this.sc, 0, sc0);
    let enc = dev.createCommandEncoder();
    let pass = enc.beginComputePass();
    (method === "cg" ? this.cgInit : this.bicgInit)(pass);
    pass.end();
    dev.queue.submit([enc.finish()]);
    let sc: Float32Array = sc0;
    for (let done = 0; done < this.opts.maxIter; done += this.opts.batch) {
      enc = dev.createCommandEncoder();
      pass = enc.beginComputePass();
      for (let i = 0; i < this.opts.batch; i++) (method === "cg" ? this.cgIter : this.bicgIter)(pass);
      pass.end();
      dev.queue.submit([enc.finish()]);
      [sc] = (await readBuffers(dev, [{ buffer: this.sc, byteLength: S.COUNT * 4 }])) as [Float32Array];
      if (sc[S.CONV] !== 0) break;
    }
    const [x] = (await readBuffers(dev, [{ buffer: this.x, byteLength: this.n * 4 }])) as [Float32Array];
    return { x, iterations: sc[S.ITER]!, rel: Math.sqrt(sc[S.RR]! / sc[S.BB]!) };
  }
}
