// Conduction on the GPU: multigrid-preconditioned CG in f32, inside an f64 iterative-refinement loop
// on the CPU.
//
// The hierarchy is the CPU reference's (mg.ts: series coarse conductances, strength-based
// semi-coarsening, red-black point Gauss-Seidel), copied level by level into one vec4f per cell
// (conductance of the lower x, y, z faces, diagonal). The GPU never sees absolute temperatures: each
// refinement pass uploads the f64 residual r = b - A theta, scaled to O(1), the GPU solves A d = r,
// and the CPU adds the correction to an f64 theta. So f32 bounds only how much each pass gains, not
// the final accuracy, which is the f64 residual's; energy closure is audited in f64 (conduction.ts).
//
// Dispatch economy follows Solver3D's pressure solver: CG scalars stay on the GPU (no readback per
// iteration), dot products are grid-stride partials finished by one workgroup, and once the CG
// residual meets the tolerance a flag turns every remaining encoded kernel into a no-op, so a batch
// of iterations can be encoded per submit and the CPU reads back one flag.

import { defineKernel, readBuffers, type BoundSpecKernel } from "webgpu-compute-kit";
import { applyOperator, type FaceOperator } from "./conduction.js";
import { buildMg, strengthSemi, type Level, type MgOptions } from "../stencil/mg.js";
import { CONV, DOT2, FINISH, L_BIND, S, TREE, UPDATE_D, UPDATE_XR, WG, type LvValues } from "../stencil/gpuCg.js";
import { checkedStorageBuffer } from "../stencil/gpuStencil.js";

const MAX_GROUPS = 1024;

const OFFSUM = /* wgsl */ `
fn offsum(c: u32) -> f32 {
  let nxy = L.nx * L.ny;
  let i = c % L.nx; let j = (c / L.nx) % L.ny; let k = c / nxy;
  var s = 0.0;
  if (i > 0u) { s += coef[c].x * x[c - 1u]; }
  if (i + 1u < L.nx) { s += coef[c + 1u].x * x[c + 1u]; }
  if (j > 0u) { s += coef[c].y * x[c - L.nx]; }
  if (j + 1u < L.ny) { s += coef[c + L.nx].y * x[c + L.nx]; }
  if (k > 0u) { s += coef[c].z * x[c - nxy]; }
  if (k + 1u < L.nz) { s += coef[c + nxy].z * x[c + nxy]; }
  return s;
}`;

const SMOOTH = {
  label: "coldplate/smooth",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, coef: { storage: "array<vec4f>" }, b: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  preamble: OFFSUM,
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
let i = index % L.nx; let j = (index / L.nx) % L.ny; let k = index / (L.nx * L.ny);
if (((i + j + k) & 1u) != L.color) { return; }
let d = coef[index].w;
if (d > 0.0) { x[index] = (b[index] + offsum(index)) / d; }`,
} as const;

/** One thread per coarse cell: coarse b = sum over its children of (b - A x); coarse x = 0. */
const RESTRICT = {
  label: "coldplate/restrict",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, sc: { storage: "array<f32>" }, coef: { storage: "array<vec4f>" }, b: { storage: "array<f32>" }, x: { storage: "array<f32>" },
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
      s += b[c] - coef[c].w * x[c] + offsum(c);
    }
  }
}
bc[index] = s;
xc[index] = 0.0;`,
} as const;

const PROLONG = {
  label: "coldplate/prolong",
  workgroupSize: WG,
  bindings: { ...L_BIND, sc: { storage: "array<f32>" }, xc: { storage: "array<f32>" }, x: { storage: "array<f32>", access: "read_write" } },
  body: /* wgsl */ `
${CONV}
if (index >= L.n) { return; }
let i = index % L.nx; let j = (index / L.nx) % L.ny; let k = index / (L.nx * L.ny);
x[index] += xc[i / L.fx + L.cnx * (j / L.fy + L.cny * (k / L.fz))];`,
} as const;

/** q = A d and partial sums of d.q (grid stride over L.groups workgroups). */
const APPLY_DOT = {
  label: "coldplate/apply-dot",
  workgroupSize: WG,
  bindings: {
    ...L_BIND, sc: { storage: "array<f32>" }, coef: { storage: "array<vec4f>" }, x: { storage: "array<f32>" },
    q: { storage: "array<f32>", access: "read_write" }, partials: { storage: "array<vec2f>", access: "read_write" },
  },
  preamble: OFFSUM + TREE,
  body: /* wgsl */ `
if (li == 0u) { wgConv = sc[${S.CONV}]; }
if (workgroupUniformLoad(&wgConv) != 0.0) { return; }
var acc = vec2f(0.0);
for (var c = gid.x; c < L.n; c += L.groups * ${WG}u) {
  let v = coef[c].w * x[c] - offsum(c);
  q[c] = v;
  acc.x += x[c] * v;
}
let t = treeSum(li, acc);
if (li == 0u) { partials[wid.x] = t; }`,
} as const;

export interface GpuSolveStats {
  /** f64 relative residual ||b - A theta|| / ||b|| after each refinement pass (index 0: before). */
  history: number[];
  /** CG iterations in each pass. */
  inner: number[];
  ms: number;
}

export interface GpuConductionOptions extends MgOptions {
  /** CG tolerance of each f32 pass (relative to its right side). */
  innerTol?: number;
  /** CG iterations encoded per submit between convergence checks. */
  batch?: number;
  maxInner?: number;
  /** Symmetric sweep pairs on the coarsest level. */
  coarseSweeps?: number;
}

export class GpuConduction {
  readonly op: FaceOperator;
  readonly levels: Level[];
  private readonly device: GPUDevice;
  private readonly n: number;
  private readonly sc: GPUBuffer;
  private readonly r: GPUBuffer;
  private readonly z: GPUBuffer;
  private readonly d: GPUBuffer;
  private readonly q: GPUBuffer;
  private readonly partials: GPUBuffer;
  private readonly groups: number;
  private readonly opts: Required<Pick<GpuConductionOptions, "innerTol" | "batch" | "maxInner" | "coarseSweeps" | "sweeps">>;
  private readonly lin: (k: BoundSpecKernel, pass: GPUComputePassEncoder, count: number) => void;
  private readonly vcycle: (pass: GPUComputePassEncoder) => void;
  private readonly initPass: (pass: GPUComputePassEncoder) => void;
  private readonly iterPass: (pass: GPUComputePassEncoder) => void;

  constructor(device: GPUDevice, op: FaceOperator, opts: GpuConductionOptions = {}) {
    this.device = device;
    this.op = op;
    this.opts = { innerTol: opts.innerTol ?? 1e-5, batch: opts.batch ?? 8, maxInner: opts.maxInner ?? 400, coarseSweeps: opts.coarseSweeps ?? 8, sweeps: opts.sweeps ?? 2 };
    const mg = buildMg(op, { coarse: opts.coarse ?? "series", semi: opts.semi ?? strengthSemi(0.25), coarsest: opts.coarsest ?? 64, smoother: "rbgs" });
    this.levels = mg.levels;
    const L0 = this.levels[0]!;
    this.n = L0.nx * L0.ny * L0.nz;
    const n = this.n;
    this.groups = Math.min(MAX_GROUPS, Math.ceil(n / WG));
    const buf = (len: number) => checkedStorageBuffer(device, Math.max(16, len * 4));
    this.sc = buf(S.COUNT);
    this.partials = checkedStorageBuffer(device, this.groups * 8);
    [this.r, this.z, this.d, this.q] = [buf(n), buf(n), buf(n), buf(n)];
    // The V-cycle's level-0 unknown is z and its right side r; the CG solution has its own buffer.
    const xsol = buf(n);

    const kSmooth = defineKernel(device, SMOOTH);
    const kRestrict = defineKernel(device, RESTRICT);
    const kProlong = defineKernel(device, PROLONG);
    const kApply = defineKernel(device, APPLY_DOT);
    const kDot = defineKernel(device, DOT2);
    const kFinish = defineKernel(device, FINISH);
    const kXr = defineKernel(device, UPDATE_XR);
    const kD = defineKernel(device, UPDATE_D);

    // Per level: coefficients, x, b (level 0: b = r, x = z).
    const coefs = this.levels.map((L) => {
      const data = packCoef(L);
      const g = checkedStorageBuffer(device, data.byteLength);
      device.queue.writeBuffer(g, 0, data);
      return g;
    });
    const xs = this.levels.map((L, l) => (l === 0 ? this.z : buf(L.nx * L.ny * L.nz)));
    const bs = this.levels.map((L, l) => (l === 0 ? this.r : buf(L.nx * L.ny * L.nz)));
    const lvVals = (l: number, color: number): LvValues => {
      const L = this.levels[l]!, C = this.levels[l + 1];
      // Pair maps send i to i >> 1 (factor 2); identity maps keep the axis (factor 1).
      const f = (m?: Int32Array) => (m && m.length > 1 && m[1] === 0 ? 2 : 1);
      return {
        nx: L.nx, ny: L.ny, nz: L.nz, n: L.nx * L.ny * L.nz, color,
        fx: C ? f(L.mapX) : 1, fy: C ? f(L.mapY) : 1, fz: C ? f(L.mapZ) : 1,
        cnx: C?.nx ?? 1, cny: C?.ny ?? 1, cnz: C?.nz ?? 1, cn: C ? C.nx * C.ny * C.nz : 1, groups: this.groups,
      };
    };
    const uni = this.levels.map((_, l) => [kSmooth.createUniform("L", lvVals(l, 0)), kSmooth.createUniform("L", lvVals(l, 1))] as const);
    const smooth = this.levels.map((_, l) =>
      [0, 1].map((color) => kSmooth.bind({ L: uni[l]![color]!, sc: this.sc, coef: coefs[l]!, b: bs[l]!, x: xs[l]! }, `smooth l${l} c${color}`)),
    );
    const restrict = this.levels.slice(0, -1).map((_, l) =>
      kRestrict.bind({ L: uni[l]![0], sc: this.sc, coef: coefs[l]!, b: bs[l]!, x: xs[l]!, bc: bs[l + 1]!, xc: xs[l + 1]! }, `restrict l${l}`),
    );
    const prolong = this.levels.slice(0, -1).map((_, l) => kProlong.bind({ L: uni[l]![0], sc: this.sc, xc: xs[l + 1]!, x: xs[l]! }, `prolong l${l}`));

    this.lin = (k, pass, count) => k.runLinear(pass, count);
    const sizes = this.levels.map((L) => L.nx * L.ny * L.nz);
    const sweeps = this.opts.sweeps;
    const last = this.levels.length - 1;
    // Level 0's x (= z) must start at zero each V-cycle: the restrict kernel zeroes coarse x, and a
    // dedicated clear does level 0.
    const clearZ = createClear(device, this.sc, this.z, n);
    this.vcycle = (pass) => {
      clearZ(pass);
      for (let l = 0; l < last; l++) {
        for (let s = 0; s < sweeps; s++) for (const c of [0, 1]) this.lin(smooth[l]![c]!, pass, sizes[l]!);
        this.lin(restrict[l]!, pass, sizes[l + 1]!);
      }
      for (let s = 0; s < this.opts.coarseSweeps; s++) {
        for (const c of [0, 1]) this.lin(smooth[last]![c]!, pass, sizes[last]!);
        for (const c of [1, 0]) this.lin(smooth[last]![c]!, pass, sizes[last]!);
      }
      for (let l = last - 1; l >= 0; l--) {
        this.lin(prolong[l]!, pass, sizes[l]!);
        for (let s = 0; s < sweeps; s++) for (const c of [1, 0]) this.lin(smooth[l]![c]!, pass, sizes[l]!);
      }
    };

    const L0u = uni[0]![0];
    const modeBuf = (m: number) => {
      const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(u, 0, new Uint32Array([m, 0, 0, 0]));
      return u;
    };
    const [m0, m1, m2] = [modeBuf(0), modeBuf(1), modeBuf(2)];
    const dotRZ = kDot.bind({ L: L0u, sc: this.sc, a: this.r, bvec: this.z, partials: this.partials }, "dot r.z");
    const fin = [m0, m1, m2].map((m, i) => kFinish.bind({ L: L0u, mode: m, sc: this.sc, partials: this.partials }, `finish ${i}`));
    const apply = kApply.bind({ L: L0u, sc: this.sc, coef: coefs[0]!, x: this.d, q: this.q, partials: this.partials }, "apply-dot");
    const xr = kXr.bind({ L: L0u, sc: this.sc, d: this.d, q: this.q, x: xsol, r: this.r }, "update x r");
    const dInit = kD.bind({ L: L0u, mode: m0, sc: this.sc, z: this.z, d: this.d }, "d = z");
    const dUpd = kD.bind({ L: L0u, mode: m1, sc: this.sc, z: this.z, d: this.d }, "d = z + beta d");
    this.initPass = (pass) => {
      this.vcycle(pass);
      dotRZ.run(pass, this.groups);
      fin[0]!.run(pass, 1);
      this.lin(dInit, pass, n);
    };
    this.iterPass = (pass) => {
      apply.run(pass, this.groups);
      fin[1]!.run(pass, 1);
      this.lin(xr, pass, n);
      this.vcycle(pass);
      dotRZ.run(pass, this.groups);
      fin[2]!.run(pass, 1);
      this.lin(dUpd, pass, n);
    };
    this.xsol = xsol;
  }

  private readonly xsol: GPUBuffer;

  /** One f32 PCG solve of A x = rhs from x = 0. Returns x and the iteration count. */
  async solveF32(rhs: Float32Array, tol = this.opts.innerTol): Promise<{ x: Float32Array; iterations: number; relResidual: number }> {
    const dev = this.device;
    dev.queue.writeBuffer(this.r, 0, rhs as Float32Array<ArrayBuffer>);
    dev.queue.writeBuffer(this.xsol, 0, new Float32Array(this.n));
    const sc0 = new Float32Array(S.COUNT);
    sc0[S.TOL2] = tol * tol;
    dev.queue.writeBuffer(this.sc, 0, sc0);
    let enc = dev.createCommandEncoder();
    let pass = enc.beginComputePass();
    this.initPass(pass);
    pass.end();
    dev.queue.submit([enc.finish()]);
    let sc: Float32Array = new Float32Array(S.COUNT);
    for (let done = 0; done < this.opts.maxInner; done += this.opts.batch) {
      enc = dev.createCommandEncoder();
      pass = enc.beginComputePass();
      for (let i = 0; i < this.opts.batch; i++) this.iterPass(pass);
      pass.end();
      dev.queue.submit([enc.finish()]);
      [sc] = (await readBuffers(dev, [{ buffer: this.sc, byteLength: S.COUNT * 4 }])) as [Float32Array];
      if (sc[S.CONV] !== 0) break;
    }
    const [x] = (await readBuffers(dev, [{ buffer: this.xsol, byteLength: this.n * 4 }])) as [Float32Array];
    return { x, iterations: sc[S.ITER]!, relResidual: Math.sqrt(sc[S.RR]! / sc[S.BB]!) };
  }

  /**
   * Solves A theta = b to `tol` (f64 relative residual) by refinement passes: r = b - A theta in f64,
   * an f32 GPU solve of A d = r / s (s = max |r|), theta += s d.
   */
  async solve(b: Float64Array, theta: Float64Array, opts: { tol?: number; maxPasses?: number } = {}): Promise<GpuSolveStats> {
    const tol = opts.tol ?? 1e-10;
    const t0 = performance.now();
    const n = this.n;
    const Ax = new Float64Array(n);
    const r = new Float64Array(n);
    let bn = 0;
    for (let c = 0; c < n; c++) bn += b[c]! * b[c]!;
    bn = Math.sqrt(bn) || 1;
    const history: number[] = [];
    const inner: number[] = [];
    const rhs = new Float32Array(n);
    for (let pass = 0; ; pass++) {
      applyOperator(this.op, theta, Ax);
      let rn = 0, rmax = 0;
      for (let c = 0; c < n; c++) {
        r[c] = b[c]! - Ax[c]!;
        rn += r[c]! * r[c]!;
        rmax = Math.max(rmax, Math.abs(r[c]!));
      }
      history.push(Math.sqrt(rn) / bn);
      if (history[history.length - 1]! <= tol || pass >= (opts.maxPasses ?? 6) || rmax === 0) break;
      for (let c = 0; c < n; c++) rhs[c] = r[c]! / rmax;
      const res = await this.solveF32(rhs);
      inner.push(res.iterations);
      for (let c = 0; c < n; c++) theta[c] += rmax * res.x[c]!;
    }
    return { history, inner, ms: performance.now() - t0 };
  }
}

/** vec4f per cell: lower x, y, z face conductances and the diagonal (f32). */
function packCoef(L: Level): Float32Array<ArrayBuffer> {
  const { nx, ny, nz } = L;
  const out = new Float32Array(nx * ny * nz * 4);
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        out[4 * c] = L.gx[i + (nx + 1) * (j + ny * k)]!;
        out[4 * c + 1] = L.gy[i + nx * (j + (ny + 1) * k)]!;
        out[4 * c + 2] = L.gz[i + nx * (j + ny * k)]!;
        out[4 * c + 3] = L.diag[c]!;
      }
  return out;
}

function createClear(device: GPUDevice, sc: GPUBuffer, target: GPUBuffer, n: number): (pass: GPUComputePassEncoder) => void {
  const k = defineKernel(device, {
    label: "coldplate/clear",
    workgroupSize: WG,
    bindings: { cnt: { uniform: "vec4u" }, sc: { storage: "array<f32>" }, t: { storage: "array<f32>", access: "read_write" } },
    body: `${CONV}\nif (index >= cnt.x) { return; }\nt[index] = 0.0;`,
  });
  const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(u, 0, new Uint32Array([n, 0, 0, 0]));
  const bound = k.bind({ cnt: u, sc, t: target }, "clear z");
  return (pass) => bound.runLinear(pass, n);
}
