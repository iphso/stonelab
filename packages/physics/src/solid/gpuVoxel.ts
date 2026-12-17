// Voxel elasticity on the GPU: the CPU reference's assembly (voxel.ts), matrix-free f32 CG with 3x3
// block Jacobi inside f64 refinement on the CPU, so f32 limits the gain per pass, not the answer.
// Slender parts have bending modes far softer than f32 CG can resolve, so the preconditioner adds a
// coarse space (rigid motions of node blocks, dense f64-factored inverse), and the operator works on
// displacement differences (K's rows sum to zero, so translation need not cancel in f32).
// The CG vector kernels are the cold plate's (gpuConduction.ts); only the operator and the
// preconditioner are new.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct } from "webgpu-compute-kit";
import { DOT2, FINISH, S, TREE, UPDATE_D, UPDATE_XR } from "../stencil/gpuCg.js";
import { assembleVoxels, type Assembly, type VoxelProblem, type VoxelSolution } from "./voxel.js";

const WG = 256, MAX_GROUPS = 1024;
const VU = uniformStruct([["mx", "u32"], ["my", "u32"], ["mz", "u32"], ["nn", "u32"], ["groups", "u32"], ["B", "u32"], ["ax", "u32"], ["ay", "u32"], ["na", "u32"], ["zr", "f32"]] as const);

/** q = K d on free dofs, and partial sums of d.q. Node by node: the eight voxels around it. */
const APPLY = {
  label: "solid/apply",
  workgroupSize: WG,
  bindings: {
    V: { uniform: VU, structName: "Vu" }, sc: { storage: "array<f32>" }, el: { storage: "array<vec2u>" }, ke: { storage: "array<f32>" },
    mask: { storage: "array<u32>" }, x: { storage: "array<f32>" }, q: { storage: "array<f32>", access: "read_write" }, partials: { storage: "array<vec2f>", access: "read_write" },
  },
  preamble: TREE + /* wgsl */ `
fn row(n: u32) -> vec3f {
  let i = i32(n % V.mx); let j = i32((n / V.mx) % V.my); let k = i32(n / (V.mx * V.my));
  var s = vec3f(0.0);
  let me = vec3f(x[3u * n], x[3u * n + 1u], x[3u * n + 2u]);
  for (var e = 0; e < 8; e++) {
    let ex = i - (e & 1); let ey = j - ((e >> 1) & 1); let ez = k - (e >> 2);
    if (ex < 0 || ey < 0 || ez < 0 || ex >= i32(V.mx) - 1 || ey >= i32(V.my) - 1 || ez >= i32(V.mz) - 1) { continue; }
    let E = el[u32(ex) + (V.mx - 1u) * (u32(ey) + (V.my - 1u) * u32(ez))];
    if (E.x == 0u) { continue; }
    let o = 576u * (E.x - 1u) + 72u * u32(e);
    var t = vec3f(0.0);
    for (var b = 0u; b < 8u; b++) {
      let m = 3u * (u32(ex) + (b & 1u) + V.mx * (u32(ey) + ((b >> 1u) & 1u) + V.my * (u32(ez) + (b >> 2u))));
      let v = vec3f(x[m], x[m + 1u], x[m + 2u]) - me;
      let c = o + 3u * b;
      t += vec3f(dot(vec3f(ke[c], ke[c + 1u], ke[c + 2u]), v), dot(vec3f(ke[c + 24u], ke[c + 25u], ke[c + 26u]), v), dot(vec3f(ke[c + 48u], ke[c + 49u], ke[c + 50u]), v));
    }
    s += bitcast<f32>(E.y) * t;
  }
  return s;
}`,
  body: /* wgsl */ `
if (li == 0u) { wgConv = sc[${S.CONV}]; }
if (workgroupUniformLoad(&wgConv) != 0.0) { return; }
var acc = vec2f(0.0);
for (var n = gid.x; n < V.nn; n += V.groups * ${WG}u) {
  let f = mask[n];
  if (f == 0u) { continue; }
  let v = row(n) * vec3f(f32(f & 1u), f32((f >> 1u) & 1u), f32(f >> 2u));
  q[3u * n] = v.x; q[3u * n + 1u] = v.y; q[3u * n + 2u] = v.z;
  acc.x += x[3u * n] * v.x + x[3u * n + 1u] * v.y + x[3u * n + 2u] * v.z;
}
let t = treeSum(li, acc);
if (li == 0u) { partials[wid.x] = t; }`,
} as const;

/** Rigid modes of a node about its block centre, coordinates in blocks. */
const BLOCK = /* wgsl */ `
fn arm(n: u32) -> vec3f {
  let c = vec3u(n % V.mx, (n / V.mx) % V.my, n / (V.mx * V.my));
  let m = vec3f(f32((V.B - 1u)) * 0.5);
  return (vec3f(c % vec3u(V.B)) - m) / f32(V.B) * vec3f(1.0, 1.0, V.zr);
}
fn freeMask(f: u32) -> vec3f { return vec3f(f32(f & 1u), f32((f >> 1u) & 1u), f32(f >> 2u)); }`;

/** Per block: total force and moment of the free residual. */
const COARSE_R = {
  label: "solid/coarse-restrict",
  workgroupSize: 64,
  bindings: { V: { uniform: VU, structName: "Vu" }, sc: { storage: "array<f32>" }, mask: { storage: "array<u32>" }, r: { storage: "array<f32>" }, cr: { storage: "array<f32>", access: "read_write" } },
  preamble: BLOCK,
  body: /* wgsl */ `
if (sc[${S.CONV}] != 0.0) { return; }
if (index >= V.na) { return; }
let a = vec3u(index % V.ax, (index / V.ax) % V.ay, index / (V.ax * V.ay)) * V.B;
var F = vec3f(0.0); var M = vec3f(0.0);
for (var k = a.z; k < min(a.z + V.B, V.mz); k++) { for (var j = a.y; j < min(a.y + V.B, V.my); j++) { for (var i = a.x; i < min(a.x + V.B, V.mx); i++) {
  let n = i + V.mx * (j + V.my * k);
  let f = mask[n];
  if (f == 0u) { continue; }
  let v = vec3f(r[3u * n], r[3u * n + 1u], r[3u * n + 2u]) * freeMask(f);
  F += v; M += cross(arm(n), v);
} } }
let o = 6u * index;
cr[o] = F.x; cr[o + 1u] = F.y; cr[o + 2u] = F.z; cr[o + 3u] = M.x; cr[o + 4u] = M.y; cr[o + 5u] = M.z;`,
} as const;

const COARSE_S = {
  label: "solid/coarse-solve",
  workgroupSize: 64,
  bindings: { V: { uniform: VU, structName: "Vu" }, sc: { storage: "array<f32>" }, inv: { storage: "array<f32>" }, cr: { storage: "array<f32>" }, ce: { storage: "array<f32>", access: "read_write" } },
  body: /* wgsl */ `
if (sc[${S.CONV}] != 0.0) { return; }
let m = 6u * V.na;
if (index >= m) { return; }
var t = 0.0;
for (var c = 0u; c < m; c++) { t += inv[index * m + c] * cr[c]; }
ce[index] = t;`,
} as const;

/** z = D^-1 r + P ce. */
const PRECOND = {
  label: "solid/precond",
  workgroupSize: WG,
  bindings: { V: { uniform: VU, structName: "Vu" }, sc: { storage: "array<f32>" }, dinv: { storage: "array<f32>" }, mask: { storage: "array<u32>" }, ce: { storage: "array<f32>" }, r: { storage: "array<f32>" }, z: { storage: "array<f32>", access: "read_write" } },
  preamble: BLOCK,
  body: /* wgsl */ `
if (sc[${S.CONV}] != 0.0) { return; }
if (index >= V.nn) { return; }
let f = mask[index];
let v = vec3f(r[3u * index], r[3u * index + 1u], r[3u * index + 2u]);
let b = vec3u(index % V.mx, (index / V.mx) % V.my, index / (V.mx * V.my)) / V.B;
let q = 6u * (b.x + V.ax * (b.y + V.ay * b.z));
let g = freeMask(f) * (vec3f(ce[q], ce[q + 1u], ce[q + 2u]) + cross(vec3f(ce[q + 3u], ce[q + 4u], ce[q + 5u]), arm(index)));
for (var a = 0u; a < 3u; a++) {
  let o = 9u * index + 3u * a;
  z[3u * index + a] = select(0.0, dot(vec3f(dinv[o], dinv[o + 1u], dinv[o + 2u]), v) + g[a], ((f >> a) & 1u) == 1u);
}`,
} as const;

interface Coarse { B: number; ax: number; ay: number; na: number; zr: number; inv: Float32Array }

/** P^T K P over rigid motions of node blocks, inverted in f64. Elements inside one block with no
 *  prescribed dof do no work under rigid motion, so only the others are visited. */
function coarseSpace(p: VoxelProblem, A: Assembly, maxBlocks: number): Coarse {
  const mx = p.nx + 1, my = p.ny + 1, mz = p.nz + 1, zr = (p.hz ?? p.h) / p.h;
  let B = 4, ax = 0, ay = 0, az = 0;
  for (; ; B++) { ax = Math.ceil(mx / B); ay = Math.ceil(my / B); az = Math.ceil(mz / B); if (ax * ay * az <= maxBlocks) break; }
  const na = ax * ay * az, m = 6 * na, K = new Float64Array(m * m), half = (B - 1) / 2;
  const dof = new Int32Array(24), Q = new Float64Array(24 * 6), KQ = new Float64Array(24 * 6);
  for (let c = 0; c < p.mat.length; c++) {
    if (p.mat[c]! < 0) continue;
    const i = c % p.nx, j = Math.floor(c / p.nx) % p.ny, k = Math.floor(c / (p.nx * p.ny));
    let cross = false, held = false;
    Q.fill(0);
    for (let a = 0; a < 8; a++) {
      const I = i + (a & 1), J = j + ((a >> 1) & 1), Z = k + (a >> 2), n = I + mx * (J + my * Z);
      const b = Math.floor(I / B) + ax * (Math.floor(J / B) + ay * Math.floor(Z / B)), x = [((I % B) - half) / B, ((J % B) - half) / B, (((Z % B) - half) / B) * zr];
      for (let d = 0; d < 3; d++) {
        dof[3 * a + d] = b;
        if (!A.free[3 * n + d]) { held = true; continue; }
        const q = 6 * (3 * a + d), e = (d + 1) % 3, f = (d + 2) % 3;
        Q[q + d] = 1; Q[q + 3 + e] = x[f]!; Q[q + 3 + f] = -x[e]!; // omega x arm
      }
      if (b !== dof[0]) cross = true;
    }
    if (!cross && !held) continue;
    const Ke = A.Ke[p.mat[c]!]!, s = p.scale ? p.scale[c]! : 1;
    const bl = [...new Set(dof)];
    for (const B2 of bl) {
      KQ.fill(0);
      for (let r = 0; r < 24; r++) for (let v = 0; v < 24; v++) if (dof[v] === B2) { const kv = s * Ke[24 * r + v]!; for (let t = 0; t < 6; t++) KQ[6 * r + t] += kv * Q[6 * v + t]!; }
      for (let r = 0; r < 24; r++) { const R = 6 * dof[r]!; for (let t = 0; t < 6; t++) { const qt = Q[6 * r + t]!; if (qt !== 0) for (let w = 0; w < 6; w++) K[(R + t) * m + 6 * B2 + w] += qt * KQ[6 * r + w]!; } }
    }
  }
  // Thin or held blocks have dependent modes: a pivot that cancels to nothing drops its mode (an
  // infinite pivot makes its row and column of the inverse zero).
  const diag = Float64Array.from({ length: m }, (_, t) => K[t * m + t]!);
  const L = K; // in-place Cholesky
  for (let r = 0; r < m; r++) for (let c = 0; c <= r; c++) {
    let v = L[r * m + c]!; for (let t = 0; t < c; t++) v -= L[r * m + t]! * L[c * m + t]!;
    if (r === c) L[r * m + r] = v > 1e-9 * diag[r]! ? Math.sqrt(v) : 1e150; else L[r * m + c] = v / L[c * m + c]!;
  }
  // inv = L^-T L^-1: rows of Li are L^-1.
  const Li = new Float64Array(m * m);
  for (let c = 0; c < m; c++) { Li[c * m + c] = 1 / L[c * m + c]!; }
  for (let r = 1; r < m; r++) { const row = Li.subarray(r * m, r * m + r); for (let t = 0; t < r; t++) { const l = L[r * m + t]!; if (l !== 0) { const o = t * m; for (let c = 0; c <= t; c++) row[c] -= l * Li[o + c]!; } } const d = 1 / L[r * m + r]!; for (let c = 0; c < r; c++) row[c] *= d; }
  const inv = new Float64Array(m * m);
  for (let t = 0; t < m; t++) for (let r = 0; r <= t; r++) { const l = Li[t * m + r]!; if (l !== 0) { const o = r * m; for (let c = 0; c <= t; c++) inv[o + c] += l * Li[t * m + c]!; } }
  return { B, ax, ay, na, zr, inv: Float32Array.from(inv) };
}

export interface GpuVoxelStats { history: number[]; inner: number[]; ms: number }

/** Same contract as solveVoxels. `tol` is the f64 relative residual; the solution says what was reached. */
export async function solveVoxelsGpu(device: GPUDevice, p: VoxelProblem, opts: { tol?: number; innerTol?: number; maxInner?: number; maxPasses?: number; batch?: number; blocks?: number } = {}): Promise<VoxelSolution & { stats: GpuVoxelStats }> {
  const t0 = performance.now(), A = assembleVoxels(p), { N, nn } = A;
  const own: GPUBuffer[] = [];
  const buf = (bytes: number) => { const b = createStorageBuffer(device, Math.max(16, bytes)); own.push(b); return b; };
  const up = (d: Float32Array | Uint32Array) => { const b = buf(d.byteLength); device.queue.writeBuffer(b, 0, d as Float32Array<ArrayBuffer>); return b; };
  // Stiffness in units of its largest entry, so f32 sees O(1) numbers whatever the caller's units.
  let kmax = 0; for (const K of A.Ke) for (const v of K) kmax = Math.max(kmax, Math.abs(v));
  kmax ||= 1;
  const ke = new Float32Array(576 * Math.max(1, A.Ke.length)); A.Ke.forEach((K, m) => { for (let i = 0; i < 576; i++) ke[576 * m + i] = K[i]! / kmax; });
  const el = new Uint32Array(2 * p.mat.length), sf = new Float32Array(el.buffer);
  for (let c = 0; c < p.mat.length; c++) { el[2 * c] = p.mat[c]! + 1; sf[2 * c + 1] = p.scale ? p.scale[c]! : 1; }
  const mask = new Uint32Array(nn), dinv = new Float32Array(9 * nn);
  for (let n = 0; n < nn; n++) {
    mask[n] = A.free[3 * n]! | (A.free[3 * n + 1]! << 1) | (A.free[3 * n + 2]! << 2);
    if (mask[n]) for (let i = 0; i < 9; i++) dinv[9 * n + i] = A.D[9 * n + i]! * kmax;
  }
  const C = coarseSpace(p, A, opts.blocks ?? 120);
  for (let i = 0; i < C.inv.length; i++) C.inv[i] *= kmax;
  const bInv = up(C.inv), cr = buf(24 * C.na), ce = buf(24 * C.na);
  const groups = Math.min(MAX_GROUPS, Math.ceil(N / WG));
  const sc = buf(S.COUNT * 4), partials = buf(groups * 8), [r, z, d, q, x] = [0, 0, 0, 0, 0].map(() => buf(4 * N)) as [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer];
  const bEl = up(el), bKe = up(ke), bMask = up(mask), bD = up(dinv);
  const kA = defineKernel(device, APPLY), kCR = defineKernel(device, COARSE_R), kCS = defineKernel(device, COARSE_S), kP = defineKernel(device, PRECOND), kDot = defineKernel(device, DOT2), kF = defineKernel(device, FINISH), kX = defineKernel(device, UPDATE_XR), kD = defineKernel(device, UPDATE_D);
  const V = kA.createUniform("V", { mx: p.nx + 1, my: p.ny + 1, mz: p.nz + 1, nn, groups, B: C.B, ax: C.ax, ay: C.ay, na: C.na, zr: C.zr });
  const L = kDot.createUniform("L", { nx: N, ny: 1, nz: 1, n: N, color: 0, fx: 1, fy: 1, fz: 1, cnx: 1, cny: 1, cnz: 1, cn: 1, groups });
  own.push(V, L);
  const mode = [0, 1, 2].map((m) => { const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(u, 0, new Uint32Array([m, 0, 0, 0])); own.push(u); return u; });
  const apply = kA.bind({ V, sc, el: bEl, ke: bKe, mask: bMask, x: d, q, partials }), cR = kCR.bind({ V, sc, mask: bMask, r, cr }), cS = kCS.bind({ V, sc, inv: bInv, cr, ce }), pr = kP.bind({ V, sc, dinv: bD, mask: bMask, ce, r, z });
  const prec = (ps: GPUComputePassEncoder) => { cR.runLinear(ps, C.na); cS.runLinear(ps, 6 * C.na); pr.runLinear(ps, nn); };
  const dot = kDot.bind({ L, sc, a: r, bvec: z, partials }), fin = mode.map((m) => kF.bind({ L, mode: m, sc, partials })), xr = kX.bind({ L, sc, d, q, x, r });
  // DOT2 gives (a.b, a.a): with a = r the second is r.r, which FINISH takes as b.b at the start.
  const dI = kD.bind({ L, mode: mode[0]!, sc, z, d }), dU = kD.bind({ L, mode: mode[1]!, sc, z, d });
  const zero = new Float32Array(N), batch = opts.batch ?? 40, maxInner = opts.maxInner ?? 6000;
  const run = async (f: (pass: GPUComputePassEncoder) => void) => { const e = device.createCommandEncoder(), ps = e.beginComputePass(); f(ps); ps.end(); device.queue.submit([e.finish()]); };
  const u = new Float64Array(N), y = new Float64Array(N), rhs = new Float32Array(N);
  for (let i = 0; i < N; i++) if (A.used[i] && !A.free[i]) u[i] = p.fixed[i]!;
  const history: number[] = [], inner: number[] = [], tol = opts.tol ?? 1e-8;
  try {
    for (let pass = 0; ; pass++) {
      A.apply(u, y);
      let rr = 0, rm = 0;
      for (let i = 0; i < N; i++) { const v = A.free[i] ? A.f[i]! - y[i]! : 0; y[i] = v; rr += v * v; rm = Math.max(rm, Math.abs(v)); }
      history.push(Math.sqrt(rr) / A.scale);
      if (history[pass]! <= tol || pass >= (opts.maxPasses ?? 6) || rm === 0) break;
      for (let i = 0; i < N; i++) rhs[i] = y[i]! / rm;
      device.queue.writeBuffer(r, 0, rhs); device.queue.writeBuffer(x, 0, zero); device.queue.writeBuffer(q, 0, zero);
      const s0 = new Float32Array(S.COUNT), want = Math.max(opts.innerTol ?? 1e-5, (0.3 * tol) / history[pass]!); s0[S.TOL2] = want * want; device.queue.writeBuffer(sc, 0, s0);
      await run((ps) => { prec(ps); dot.run(ps, groups); fin[0]!.run(ps, 1); dI.runLinear(ps, N); });
      let s: Float32Array = s0;
      for (let done = 0; done < maxInner; done += batch) {
        await run((ps) => { for (let k = 0; k < batch; k++) { apply.run(ps, groups); fin[1]!.run(ps, 1); xr.runLinear(ps, N); prec(ps); dot.run(ps, groups); fin[2]!.run(ps, 1); dU.runLinear(ps, N); } });
        [s] = (await readBuffers(device, [{ buffer: sc, byteLength: S.COUNT * 4 }])) as [Float32Array];
        if (s[S.CONV] !== 0) break;
        if (!Number.isFinite(s[S.RR]!)) throw new Error("solveVoxelsGpu: CG diverged");
      }
      inner.push(s[S.ITER]!);
      const [dx] = (await readBuffers(device, [{ buffer: x, byteLength: 4 * N }])) as [Float32Array];
      for (let i = 0; i < N; i++) u[i] += (rm / kmax) * dx[i]!;
    }
  } finally { own.forEach((b) => b.destroy()); }
  return { u, iterations: inner.reduce((a, b) => a + b, 0), relResidual: history[history.length - 1]!, ...A.finish(u), stats: { history, inner, ms: performance.now() - t0 } };
}
