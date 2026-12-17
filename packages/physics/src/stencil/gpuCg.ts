// GPU conjugate-gradient steps (f32) shared by the matrix-free solvers: coldplate/gpuConduction.ts
// (conduction, multigrid-preconditioned) and solid/gpuVoxel.ts, solid/gpuTopo.ts (voxel elasticity).
// The CG scalars stay on the GPU in `sc` (layout S): dot products are grid-stride partials (DOT2)
// finished by one workgroup (FINISH), and once the residual meets the tolerance CONV is set and every
// remaining encoded kernel is a no-op, so a batch of iterations is encoded per submit and the CPU
// reads back one flag. Each kernel binds the level uniform LV; the CG steps read only n and groups.
// (Moved here from coldplate/gpuConduction.ts; stencil/gpuStencil.ts is the general 7-point solver.)

import { uniformStruct } from "webgpu-compute-kit";

export const WG = 256;

/** Scalars buffer layout. */
export const S = { RZ: 0, DQ: 1, ALPHA: 2, BETA: 3, RR: 4, BB: 5, TOL2: 6, CONV: 7, ITER: 8, COUNT: 16 } as const;

export const LV = uniformStruct([
  ["nx", "u32"],
  ["ny", "u32"],
  ["nz", "u32"],
  ["n", "u32"],
  ["color", "u32"],
  ["fx", "u32"],
  ["fy", "u32"],
  ["fz", "u32"],
  ["cnx", "u32"],
  ["cny", "u32"],
  ["cnz", "u32"],
  ["cn", "u32"],
  ["groups", "u32"],
] as const);

export type LvValues = Record<"nx" | "ny" | "nz" | "n" | "color" | "fx" | "fy" | "fz" | "cnx" | "cny" | "cnz" | "cn" | "groups", number>;

export const L_BIND = { L: { uniform: LV, structName: "Lv" } } as const;

export const TREE = /* wgsl */ `
var<workgroup> red: array<vec2f, ${WG}>;
var<workgroup> wgConv: f32;
fn treeSum(li: u32, v: vec2f) -> vec2f {
  red[li] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) { red[li] = red[li] + red[li + s]; }
    workgroupBarrier();
  }
  return red[0];
}`;

export const CONV = `if (sc[${S.CONV}] != 0.0) { return; }`;

/** Partial sums of (a.b, a.a) -- r.z and r.r, or b.b. */
export const DOT2 = {
  label: "stencil/cg/dot2",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, a: { storage: "array<f32>" }, bvec: { storage: "array<f32>" }, partials: { storage: "array<vec2f>", access: "read_write" } },
  preamble: TREE,
  body: /* wgsl */ `
if (li == 0u) { wgConv = sc[${S.CONV}]; }
if (workgroupUniformLoad(&wgConv) != 0.0) { return; }
var acc = vec2f(0.0);
for (var c = gid.x; c < L.n; c += L.groups * ${WG}u) { acc += vec2f(a[c] * bvec[c], a[c] * a[c]); }
let t = treeSum(li, acc);
if (li == 0u) { partials[wid.x] = t; }`,
} as const;

/** One workgroup: sums the partials, then the CG scalar step chosen by `mode`. */
export const FINISH = {
  label: "stencil/cg/finish",
  workgroupSize: WG,
  bindings: { ...L_BIND, mode: { uniform: "vec4u" }, sc: { storage: "array<f32>", access: "read_write" }, partials: { storage: "array<vec2f>" } },
  preamble: TREE,
  body: /* wgsl */ `
if (li == 0u) { wgConv = sc[${S.CONV}]; }
if (workgroupUniformLoad(&wgConv) != 0.0) { return; }
var acc = vec2f(0.0);
for (var g = li; g < L.groups; g += ${WG}u) { acc += partials[g]; }
let t = treeSum(li, acc);
if (li != 0u) { return; }
switch (mode.x) {
  case 0u: { sc[${S.RZ}] = t.x; sc[${S.BB}] = t.y; sc[${S.RR}] = t.y; }            // init: r.z, b.b
  case 1u: { sc[${S.DQ}] = t.x; sc[${S.ALPHA}] = select(0.0, sc[${S.RZ}] / t.x, t.x != 0.0); } // alpha
  case 2u: {                                                                         // r.z new, r.r
    sc[${S.RR}] = t.y;
    sc[${S.ITER}] += 1.0;
    sc[${S.BETA}] = select(0.0, t.x / sc[${S.RZ}], sc[${S.RZ}] != 0.0);
    sc[${S.RZ}] = t.x;
    if (t.y <= sc[${S.TOL2}] * sc[${S.BB}]) { sc[${S.CONV}] = 1.0; }
  }
  default: {}
}`,
} as const;

/** x += alpha d, r -= alpha q. */
export const UPDATE_XR = {
  label: "stencil/cg/update-xr",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, sc: { storage: "array<f32>" }, d: { storage: "array<f32>" }, q: { storage: "array<f32>" },
    x: { storage: "array<f32>", access: "read_write" }, r: { storage: "array<f32>", access: "read_write" },
  },
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
let a = sc[${S.ALPHA}];
x[index] += a * d[index];
r[index] -= a * q[index];`,
} as const;

/** d = z + beta d (mode 1) or d = z (mode 0, init). */
export const UPDATE_D = {
  label: "stencil/cg/update-d",
  workgroupSize: WG,
  bindings: { ...L_BIND, mode: { uniform: "vec4u" }, sc: { storage: "array<f32>" }, z: { storage: "array<f32>" }, d: { storage: "array<f32>", access: "read_write" } },
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
d[index] = select(z[index], z[index] + sc[${S.BETA}] * d[index], mode.x == 1u);`,
} as const;
