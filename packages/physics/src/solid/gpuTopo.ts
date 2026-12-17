// The optimizer's solver: one element stiffness times a density per voxel, solved again and again as the
// densities move. Matrix-free f32 CG with a geometric multigrid preconditioner (block-Jacobi smoothing,
// densities averaged onto coarser grids, dense inverse on the coarsest). Same CG vector kernels as
// gpuVoxel.ts, whose general solver rebuilds everything per call. Buffers persist between solves.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct } from "webgpu-compute-kit";
import { DOT2, FINISH, S, TREE, UPDATE_D, UPDATE_XR } from "../stencil/gpuCg.js";
import { bMatrix, type VoxelProblem } from "./voxel.js";

const WG = 256, OMEGA = 0.55;
const LU = uniformStruct([["mx", "u32"], ["my", "u32"], ["mz", "u32"], ["nn", "u32"], ["groups", "u32"], ["fx", "u32"], ["fy", "u32"], ["fz", "u32"]] as const);
const ROW = /* wgsl */ `
fn row(n: u32) -> vec3f {
  let i = i32(n % V.mx); let j = i32((n / V.mx) % V.my); let k = i32(n / (V.mx * V.my));
  var s = vec3f(0.0); let me = vec3f(x[3u*n], x[3u*n+1u], x[3u*n+2u]);
  for (var e = 0; e < 8; e++) {
    let ex = i - (e & 1); let ey = j - ((e >> 1) & 1); let ez = k - (e >> 2);
    if (ex < 0 || ey < 0 || ez < 0 || ex >= i32(V.mx) - 1 || ey >= i32(V.my) - 1 || ez >= i32(V.mz) - 1) { continue; }
    let w = el[u32(ex) + (V.mx - 1u) * (u32(ey) + (V.my - 1u) * u32(ez))];
    var t = vec3f(0.0);
    for (var b = 0u; b < 8u; b++) {
      let m = 3u * (u32(ex) + (b & 1u) + V.mx * (u32(ey) + ((b >> 1u) & 1u) + V.my * (u32(ez) + (b >> 2u))));
      let v = vec3f(x[m], x[m+1u], x[m+2u]) - me; let c = 72u * u32(e) + 3u * b;
      t += vec3f(dot(vec3f(ke[c], ke[c+1u], ke[c+2u]), v), dot(vec3f(ke[c+24u], ke[c+25u], ke[c+26u]), v), dot(vec3f(ke[c+48u], ke[c+49u], ke[c+50u]), v));
    }
    s += w * t;
  }
  return s;
}`;
const FREE = /* wgsl */ `fn fm(f: u32) -> vec3f { return vec3f(f32(f & 1u), f32((f >> 1u) & 1u), f32(f >> 2u)); }`;
const V = { uniform: LU, structName: "Vu" } as const, F = { storage: "array<f32>" } as const, FW = { storage: "array<f32>", access: "read_write" } as const, UI = { storage: "array<u32>" } as const;
const skip = `if (sc[${S.CONV}] != 0.0) { return; }`;
/** q = K d, partial sums of d.q. */
const APPLY = {
  label: "topo/apply", workgroupSize: WG,
  bindings: { V, sc: F, el: F, ke: F, mask: UI, x: F, q: FW, partials: { storage: "array<vec2f>", access: "read_write" } },
  preamble: TREE + ROW + FREE,
  body: /* wgsl */ `
if (li == 0u) { wgConv = sc[${S.CONV}]; }
if (workgroupUniformLoad(&wgConv) != 0.0) { return; }
var acc = vec2f(0.0);
for (var n = gid.x; n < V.nn; n += V.groups * ${WG}u) { let v = row(n) * fm(mask[n]); q[3u*n] = v.x; q[3u*n+1u] = v.y; q[3u*n+2u] = v.z; acc.x += x[3u*n]*v.x + x[3u*n+1u]*v.y + x[3u*n+2u]*v.z; }
let t = treeSum(li, acc); if (li == 0u) { partials[wid.x] = t; }`,
} as const;
/** r = b - K x. */
const RES = {
  label: "topo/res", workgroupSize: 64, bindings: { V, sc: F, el: F, ke: F, mask: UI, x: F, b: F, r: FW }, preamble: ROW + FREE,
  body: /* wgsl */ `${skip} if (index >= V.nn) { return; } let n = index; let v = (vec3f(b[3u*n], b[3u*n+1u], b[3u*n+2u]) - row(n)) * fm(mask[n]); r[3u*n] = v.x; r[3u*n+1u] = v.y; r[3u*n+2u] = v.z;`,
} as const;
const jac = (set: string) => ({
  label: "topo/jac", workgroupSize: 64, bindings: { V, sc: F, dinv: F, r: F, x: FW },
  body: /* wgsl */ `${skip} if (index >= V.nn) { return; } let n = index; let v = vec3f(r[3u*n], r[3u*n+1u], r[3u*n+2u]);
for (var a = 0u; a < 3u; a++) { let o = 9u*n + 3u*a; x[3u*n+a] = ${set} ${OMEGA} * dot(vec3f(dinv[o], dinv[o+1u], dinv[o+2u]), v); }`,
}) as const;
/** Coarse load: transpose of trilinear interpolation; V is the coarse level, f its coarsening per axis. */
const RESTRICT = {
  label: "topo/restrict", workgroupSize: 64, bindings: { V, W: { uniform: LU, structName: "Wu" }, sc: F, mask: UI, r: F, b: FW }, preamble: FREE,
  body: /* wgsl */ `${skip} if (index >= V.nn) { return; }
let c = vec3i(i32(index % V.mx), i32((index / V.mx) % V.my), i32(index / (V.mx * V.my))); let f = vec3i(i32(V.fx), i32(V.fy), i32(V.fz)); var s = vec3f(0.0);
for (var k = 1 - f.z; k < f.z; k++) { for (var j = 1 - f.y; j < f.y; j++) { for (var i = 1 - f.x; i < f.x; i++) {
  let p = c * f + vec3i(i, j, k); if (any(p < vec3i(0)) || p.x >= i32(W.mx) || p.y >= i32(W.my) || p.z >= i32(W.mz)) { continue; }
  let n = 3u * u32(p.x + i32(W.mx) * (p.y + i32(W.my) * p.z)); let w = (1.0 - abs(f32(i)) / f32(f.x)) * (1.0 - abs(f32(j)) / f32(f.y)) * (1.0 - abs(f32(k)) / f32(f.z));
  s += w * vec3f(r[n], r[n+1u], r[n+2u]);
} } }
s *= fm(mask[index]); b[3u*index] = s.x; b[3u*index+1u] = s.y; b[3u*index+2u] = s.z;`,
} as const;
const PROLONG = {
  label: "topo/prolong", workgroupSize: 64, bindings: { V, W: { uniform: LU, structName: "Wu" }, sc: F, mask: UI, e: F, x: FW }, preamble: FREE,
  body: /* wgsl */ `${skip} if (index >= W.nn) { return; }
let p = vec3u(index % W.mx, (index / W.mx) % W.my, index / (W.mx * W.my)); let f = vec3u(V.fx, V.fy, V.fz); let c = p / f; let t = vec3f(p % f) / vec3f(f); var s = vec3f(0.0);
for (var a = 0u; a < 8u; a++) { let o = vec3u(a & 1u, (a >> 1u) & 1u, a >> 2u); let w3 = mix(1.0 - t, t, vec3f(o)); let w = w3.x * w3.y * w3.z; if (w == 0.0) { continue; } let q = c + o; let n = 3u * (q.x + V.mx * (q.y + V.my * q.z)); s += w * vec3f(e[n], e[n+1u], e[n+2u]); }
s *= fm(mask[index]); x[3u*index] += s.x; x[3u*index+1u] += s.y; x[3u*index+2u] += s.z;`,
} as const;
const DENSE = {
  label: "topo/dense", workgroupSize: 64, bindings: { V, sc: F, inv: F, b: F, x: FW },
  body: /* wgsl */ `${skip} let m = 3u * V.nn; if (index >= m) { return; } var t = 0.0; for (var c = 0u; c < m; c++) { t += inv[index * m + c] * b[c]; } x[index] = t;`,
} as const;

interface Level { nx: number; ny: number; nz: number; nn: number; f: [number, number, number]; Ke: Float64Array; scale: Float32Array; mask: Uint32Array; el: GPUBuffer; dinv: GPUBuffer; maskB: GPUBuffer; x: GPUBuffer; b: GPUBuffer; r: GPUBuffer; u: GPUBuffer }

/** Cells square in plane (as bMatrix takes them). */
function stiffness(C: Float64Array, h: readonly [number, number, number]): Float64Array {
  const K = new Float64Array(576), s = 1 / Math.sqrt(3);
  for (let g = 0; g < 8; g++) {
    const B = bMatrix([g & 1 ? s : -s, g & 2 ? s : -s, g & 4 ? s : -s], h[0], h[2]);
    for (let a = 0; a < 24; a++) for (let b = 0; b < 24; b++) { let v = 0; for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) v += B[24 * i + a]! * C[6 * i + j]! * B[24 * j + b]!; K[24 * a + b] += (v * h[0] * h[1] * h[2]) / 8; }
  }
  return K;
}

/** Solver for problems on one grid with one palette entry and all cells present (as TopoOpt poses them). */
export class GpuTopo {
  private L: Level[] = []; private inv!: GPUBuffer; private cg!: (rhs: Float32Array, tol: number, most?: number) => Promise<{ x: Float32Array; iterations: number; rel: number }>;
  private kmax = 0; private held: Float64Array | null = null; private last: Float64Array | null = null; private age = 0; private own: GPUBuffer[] = [];
  /** Of the last solve: CG's own f32 residual, not a true one. */
  iterations = 0; rel = 0; ms = { prep: 0, coarse: 0, cg: 0 };
  constructor(readonly device: GPUDevice, readonly tol = 1e-4) {}
  private buf(n: number) { const b = createStorageBuffer(this.device, Math.max(16, n)); this.own.push(b); return b; }
  private up(d: Float32Array | Uint32Array) { const b = this.buf(d.byteLength); this.device.queue.writeBuffer(b, 0, d as Float32Array<ArrayBuffer>); return b; }
  private build(p: VoxelProblem): void {
    const C = p.palette[0]!; let dims: [number, number, number] = [p.nx, p.ny, p.nz], h: [number, number, number] = [p.h, p.h, p.hz ?? p.h], f: [number, number, number] = [1, 1, 1], mask: Uint32Array = new Uint32Array((p.nx + 1) * (p.ny + 1) * (p.nz + 1));
    for (let n = 0; n < mask.length; n++) for (let d = 0; d < 3; d++) if (Number.isNaN(p.fixed[3 * n + d]!)) mask[n] = mask[n]! | (1 << d);
    for (;;) {
      const [nx, ny, nz] = dims, nn = (nx + 1) * (ny + 1) * (nz + 1), Ke = stiffness(C, h);
      if (!this.L.length) for (const v of Ke) this.kmax = Math.max(this.kmax, Math.abs(v));
      this.L.push({ nx, ny, nz, nn, f, Ke, scale: new Float32Array(nx * ny * nz), mask, el: this.buf(4 * nx * ny * nz), dinv: this.buf(36 * nn), maskB: this.up(mask), x: this.buf(12 * nn), b: this.buf(12 * nn), r: this.buf(12 * nn), u: null as never });
      if (3 * nn <= 1000) break;
      if (nx % 2 || ny % 2) throw new Error(`GpuTopo: ${nx} x ${ny} does not halve`);
      const g: [number, number, number] = [2, 2, nz % 2 === 0 ? 2 : 1], nd: [number, number, number] = [nx / 2, ny / 2, nz / g[2]], m2 = new Uint32Array((nd[0] + 1) * (nd[1] + 1) * (nd[2] + 1));
      for (let k = 0; k <= nd[2]; k++) for (let j = 0; j <= nd[1]; j++) for (let i = 0; i <= nd[0]; i++) m2[i + (nd[0] + 1) * (j + (nd[1] + 1) * k)] = mask[2 * i + (nx + 1) * (2 * j + (ny + 1) * g[2] * k)]!;
      // A support between coarse nodes (a foot's line) moves to the nearest one, or the coarse problem would be loose.
      for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) { const q = mask[i + (nx + 1) * (j + (ny + 1) * k)]!; if (q === 7 || (i % 2 === 0 && j % 2 === 0 && k % g[2] === 0)) continue; const c = [i, j, k].map((v, d) => Math.min(nd[d]!, Math.round(v / g[d]!))); m2[c[0]! + (nd[0] + 1) * (c[1]! + (nd[1] + 1) * c[2]!)]! &= q; }
      dims = nd; h = [2 * h[0], 2 * h[1], g[2] * h[2]]; f = g; mask = m2;
    }
    const D = this.device, N = 3 * this.L[0]!.nn, bot = this.L.at(-1)!, m = 3 * bot.nn; this.inv = this.buf(4 * m * m);
    const groups = Math.min(1024, Math.ceil(N / WG)), sc = this.buf(S.COUNT * 4), partials = this.buf(groups * 8), d = this.buf(4 * N), q = this.buf(4 * N), x = this.buf(4 * N), r = this.L[0]!.b, z = this.L[0]!.x;
    const kA = defineKernel(D, APPLY), kR = defineKernel(D, RES), k0 = defineKernel(D, jac("")), kJ = defineKernel(D, jac("x[3u*n+a] +")), kD = defineKernel(D, RESTRICT), kP = defineKernel(D, PROLONG), kS = defineKernel(D, DENSE), kDot = defineKernel(D, DOT2), kF = defineKernel(D, FINISH), kX = defineKernel(D, UPDATE_XR), kU = defineKernel(D, UPDATE_D);
    const ke = this.L.map((l) => this.up(Float32Array.from(l.Ke, (v) => v / this.kmax)));
    for (const l of this.L) { l.u = kA.createUniform("V", { mx: l.nx + 1, my: l.ny + 1, mz: l.nz + 1, nn: l.nn, groups, fx: l.f[0], fy: l.f[1], fz: l.f[2] }); this.own.push(l.u); }
    const vec = kDot.createUniform("L", { nx: N, ny: 1, nz: 1, n: N, color: 0, fx: 1, fy: 1, fz: 1, cnx: 1, cny: 1, cnz: 1, cn: 1, groups });
    const mode = [0, 1, 2].map((v) => { const u = D.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); D.queue.writeBuffer(u, 0, new Uint32Array([v, 0, 0, 0])); return u; });
    this.own.push(vec, ...mode);
    const ops = this.L.map((l, i) => {
      const c = this.L[i + 1];
      return {
        n: l.nn, j0: k0.bind({ V: l.u, sc, dinv: l.dinv, r: l.b, x: l.x }), res: kR.bind({ V: l.u, sc, el: l.el, ke: ke[i]!, mask: l.maskB, x: l.x, b: l.b, r: l.r }), jac: kJ.bind({ V: l.u, sc, dinv: l.dinv, r: l.r, x: l.x }),
        down: c && kD.bind({ V: c.u, W: l.u, sc, mask: c.maskB, r: l.r, b: c.b }), up: c && kP.bind({ V: c.u, W: l.u, sc, mask: l.maskB, e: c.x, x: l.x }), cn: c?.nn ?? 0,
      };
    });
    const dense = kS.bind({ V: bot.u, sc, inv: this.inv, b: bot.b, x: bot.x });
    const cycle = (ps: GPUComputePassEncoder, i = 0): void => {
      const o = ops[i]!; if (!o.down) { dense.runLinear(ps, m); return; }
      const smooth = () => { o.res.runLinear(ps, o.n); o.jac.runLinear(ps, o.n); };
      o.j0.runLinear(ps, o.n); smooth(); smooth(); o.res.runLinear(ps, o.n); o.down.runLinear(ps, o.cn); cycle(ps, i + 1); o.up!.runLinear(ps, o.n); smooth(); smooth(); smooth();
    };
    const apply = kA.bind({ V: this.L[0]!.u, sc, el: this.L[0]!.el, ke: ke[0]!, mask: this.L[0]!.maskB, x: d, q, partials }), dot = kDot.bind({ L: vec, sc, a: r, bvec: z, partials }), fin = mode.map((u) => kF.bind({ L: vec, mode: u, sc, partials })), xr = kX.bind({ L: vec, sc, d, q, x, r }), dI = kU.bind({ L: vec, mode: mode[0]!, sc, z, d }), dU = kU.bind({ L: vec, mode: mode[1]!, sc, z, d });
    const run = (fn: (ps: GPUComputePassEncoder) => void) => { const e = D.createCommandEncoder(), ps = e.beginComputePass(); fn(ps); ps.end(); D.queue.submit([e.finish()]); }, zero = new Float32Array(N);
    this.cg = async (rhs, tol, most = 400) => {
      const s0 = new Float32Array(S.COUNT); s0[S.TOL2] = tol * tol;
      D.queue.writeBuffer(sc, 0, s0); D.queue.writeBuffer(r, 0, rhs as Float32Array<ArrayBuffer>); D.queue.writeBuffer(x, 0, zero); D.queue.writeBuffer(q, 0, zero);
      run((ps) => { cycle(ps); dot.run(ps, groups); fin[0]!.run(ps, 1); dI.runLinear(ps, N); });
      let s: Float32Array = s0;
      for (let k = 0; k < most; k += 8) {
        run((ps) => { for (let t = 0; t < 8; t++) { apply.run(ps, groups); fin[1]!.run(ps, 1); xr.runLinear(ps, N); cycle(ps); dot.run(ps, groups); fin[2]!.run(ps, 1); dU.runLinear(ps, N); } });
        [s] = (await readBuffers(D, [{ buffer: sc, byteLength: S.COUNT * 4 }])) as [Float32Array];
        if (s[S.CONV] !== 0) break;
        if (!Number.isFinite(s[S.RR]!)) throw new Error("GpuTopo: CG diverged");
      }
      const [o] = (await readBuffers(D, [{ buffer: x, byteLength: 4 * N }])) as [Float32Array];
      return { x: o, iterations: s[S.ITER]!, rel: Math.sqrt(s[S.RR]! / (s[S.BB]! || 1)) };
    };
  }
  private densities(scale: Float64Array): void {
    const t0 = performance.now(), L = this.L; L[0]!.scale.set(scale);
    for (let q = 1; q < L.length; q++) {
      const a = L[q - 1]!, b = L[q]!, [fx, fy, fz] = b.f, w = 1 / (fx * fy * fz); b.scale.fill(0);
      for (let c = 0; c < a.scale.length; c++) { const i = c % a.nx, j = Math.floor(c / a.nx) % a.ny, k = Math.floor(c / (a.nx * a.ny)); b.scale[Math.floor(i / fx) + b.nx * (Math.floor(j / fy) + b.ny * Math.floor(k / fz))]! += w * a.scale[c]!; }
    }
    for (const l of L) {
      this.device.queue.writeBuffer(l.el, 0, l.scale as Float32Array<ArrayBuffer>);
      const mx = l.nx + 1, my = l.ny + 1, D = new Float64Array(9 * l.nn), o = new Float32Array(9 * l.nn);
      for (let c = 0; c < l.scale.length; c++) {
        const i = c % l.nx, j = Math.floor(c / l.nx) % l.ny, k = Math.floor(c / (l.nx * l.ny)), s = l.scale[c]! / this.kmax;
        for (let a = 0; a < 8; a++) { const n = 9 * (i + (a & 1) + mx * (j + ((a >> 1) & 1) + my * (k + (a >> 2)))); for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) D[n + 3 * x + y]! += s * l.Ke[24 * (3 * a + x) + 3 * a + y]!; }
      }
      for (let n = 0; n < l.nn; n++) {
        const q = 9 * n, m = l.mask[n]!; if (!m) continue;
        const held = (x: number) => !((m >> x) & 1);
        for (let x = 0; x < 3; x++) if (held(x)) for (let y = 0; y < 3; y++) { D[q + 3 * x + y] = x === y ? 1 : 0; D[q + 3 * y + x] = x === y ? 1 : 0; }
        const a = D[q]!, b = D[q + 1]!, c = D[q + 2]!, e = D[q + 4]!, f = D[q + 5]!, i = D[q + 8]!, A = e * i - f * f, B = c * f - b * i, E = b * f - c * e, det = a * A + b * B + c * E;
        o.set([A / det, B / det, E / det, B / det, (a * i - c * c) / det, (b * c - a * f) / det, E / det, (b * c - a * f) / det, (a * e - b * b) / det], q);
        for (let x = 0; x < 3; x++) if (held(x)) for (let y = 0; y < 3; y++) { o[q + 3 * x + y] = 0; o[q + 3 * y + x] = 0; }
      }
      this.device.queue.writeBuffer(l.dinv, 0, o as Float32Array<ArrayBuffer>);
    }
    this.ms.prep += performance.now() - t0;
    // Only a preconditioner, so it may lag the densities.
    if (this.age++ % 10 === 0) this.coarse();
  }
  private coarse(): void {
    const t0 = performance.now(), l = this.L.at(-1)!, m = 3 * l.nn, mx = l.nx + 1, my = l.ny + 1, A = new Float64Array(m * m), d = new Int32Array(24), held = new Uint8Array(m);
    for (let n = 0; n < l.nn; n++) for (let x = 0; x < 3; x++) if (!((l.mask[n]! >> x) & 1)) { A[(3 * n + x) * (m + 1)] = 1; held[3 * n + x] = 1; }
    for (let c = 0; c < l.scale.length; c++) {
      const i = c % l.nx, j = Math.floor(c / l.nx) % l.ny, k = Math.floor(c / (l.nx * l.ny)), s = l.scale[c]! / this.kmax;
      for (let a = 0; a < 8; a++) { const n = i + (a & 1) + mx * (j + ((a >> 1) & 1) + my * (k + (a >> 2))); for (let x = 0; x < 3; x++) d[3 * a + x] = held[3 * n + x] ? -1 : 3 * n + x; }
      for (let r = 0; r < 24; r++) if (d[r]! >= 0) for (let q = 0; q < 24; q++) if (d[q]! >= 0) A[d[r]! * m + d[q]!]! += s * l.Ke[24 * r + q]!;
    }
    for (let r = 0; r < m; r++) for (let c = 0; c <= r; c++) { let v = A[r * m + c]!; for (let t = 0; t < c; t++) v -= A[r * m + t]! * A[c * m + t]!; A[r * m + c] = r === c ? Math.sqrt(Math.max(v, 1e-12)) : v / A[c * m + c]!; }
    const Li = new Float64Array(m * m), I = new Float64Array(m * m);
    for (let r = 0; r < m; r++) { const row = Li.subarray(r * m, r * m + m), q = 1 / A[r * m + r]!; for (let t = 0; t < r; t++) { const v = A[r * m + t]!; if (v !== 0) { const o = t * m; for (let c = 0; c <= t; c++) row[c]! -= v * Li[o + c]!; } } for (let c = 0; c < r; c++) row[c]! *= q; row[r] = q; }
    for (let t = 0; t < m; t++) for (let r = 0; r <= t; r++) { const v = Li[t * m + r]!; if (v !== 0) { const o = r * m; for (let c = 0; c <= t; c++) I[o + c]! += v * Li[t * m + c]!; } }
    for (let r = 0; r < m; r++) if (held[r]) for (let c = 0; c < m; c++) { I[r * m + c] = 0; I[c * m + r] = 0; }
    this.device.queue.writeBuffer(this.inv, 0, Float32Array.from(I)); this.ms.coarse += performance.now() - t0;
  }
  /** TopoOpt's solver. Prescribed displacements must be zero. */
  solve = (p: VoxelProblem): Promise<{ u: Float64Array }> => this.run(p, this.tol, false);
  /** A solve that does not depend on what this solver did before: the coarse level rebuilt for these densities, CG
   *  from zero to `tol`. `solve` lets the coarse level lag (rebuilt every tenth change), so at a loose tol its answer
   *  carries the solver's history; this one is a function of the problem alone. For judging, not optimizer steps. */
  fresh = (tol = 1e-6): ((p: VoxelProblem) => Promise<{ u: Float64Array }>) => (p) => this.run(p, tol, true);
  private async run(p: VoxelProblem, tol: number, fresh: boolean): Promise<{ u: Float64Array }> {
    if (!this.L.length) { this.build(p); this.held = p.fixed.slice(); }
    else if (p.fixed.length !== this.held!.length || p.fixed.some((v, i) => Number.isNaN(v) !== Number.isNaN(this.held![i]!))) throw new Error("GpuTopo: built for other supports; one solver per set of supports");
    if (fresh) { this.last = p.scale!.slice(); this.age = 0; this.densities(p.scale!); this.age = 0; } // and the next plain solve rebuilds it for its own densities
    else if (!this.last || p.scale!.some((v, i) => v !== this.last![i])) { this.last = p.scale!.slice(); this.densities(p.scale!); }
    const f = new Float32Array(p.force!.length); let m = 0;
    for (let i = 0; i < f.length; i++) if (Number.isNaN(p.fixed[i]!)) { f[i] = p.force![i]!; m = Math.max(m, Math.abs(f[i]!)); }
    if (!m) return { u: new Float64Array(f.length) };
    for (let i = 0; i < f.length; i++) f[i] = f[i]! / m;
    const t0 = performance.now(), s = await this.cg(f, tol, fresh ? 4000 : 400); this.ms.cg += performance.now() - t0; this.iterations = s.iterations; this.rel = s.rel;
    if (fresh && !(s.rel <= tol)) throw new Error(`GpuTopo: fresh solve stopped at ${s.rel.toExponential(1)} (asked ${tol}) after ${s.iterations} iterations`);
    return { u: Float64Array.from(s.x, (v) => (v * m) / this.kmax) };
  }
  destroy(): void { for (const b of this.own) b.destroy(); }
}
