// k-omega SST update on the GPU: the GPU twin of SstModel.update (rans.ts), term for term, running
// on GpuSimplec's own buffers -- velocities are read where the flow solver keeps them and mu_eff and
// the wall-function viscosity are written into its static block -- so a RANS coupling cycle has no
// CPU round trip except a 16-byte reduction read.
//
// Per update: one closure kernel (strain rate S2, cross diffusion CD, blending F1, the k and omega
// sources, the effective diffusivities), then for k and then omega an assembly kernel that writes the
// linearised equation straight into a GpuStencilSolver's fine level together with the correction
// right side r = b - A phi, a BiCGStab solve of A dphi = r (multigrid-preconditioned, f32), and
// phi += dphi; last a kernel forming nu_t at the new state and mu_eff = mu + rho nu_t.
//
// Same discretisation as rans.ts (upwind convection with the face velocities, arithmetic-mean face
// diffusivity, Patankar linearisation, implicit under-relaxation); omega in wall-adjacent cells is
// pinned with a per-row penalty (1e6 x the row's diagonal) instead of the CPU's global 1e8 x max one,
// which keeps the f32 Krylov norms meaningful. The coarse multigrid levels are rebuilt on the CPU
// from the GPU fine level every `refreshEvery` updates (a stale coarse level only weakens the
// preconditioner). One-time data (wall distance, inflow values, initial fields) come from SstModel.

import { defineKernel, readBuffers } from "webgpu-compute-kit";
import { SST, CMU25, KAPPA, SPALDING_E, YPLUS_LAM } from "../turbulence/sst.js";

import type { GpuSimplec } from "./gpuSimplec.js";
import { G_RATIO, type SstModel } from "./rans.js";
import { buildMg, strengthSemi, type Level } from "../stencil/mg.js";
import { checkedStorageBuffer, GpuStencilSolver, S, unpackLevel } from "../stencil/gpuStencil.js";

const WG = 256;

const f32s = (x: number) => {
  const s = Math.fround(x).toString();
  return /[.eE]/.test(s) ? s : s + ".0";
};

export interface GpuSstOptions {
  /** BiCGStab iterations per equation and update (stops early at `tol`). */
  iters?: number;
  tol?: number;
  /** Rebuild the coarse multigrid levels every this many updates (default 10). */
  refreshEvery?: number;
}

export interface GpuSstUpdate {
  /** Largest change of nu_t over the update / largest nu_t. */
  dNut: number;
  nutMax: number;
  /** Largest change of a face velocity since the previous update / largest |u|. */
  du: number;
}

export class GpuSst {
  readonly sst: SstModel;
  private readonly device: GPUDevice;
  private readonly gs: GpuSimplec;
  private readonly n: number;
  private readonly kw: GPUBuffer;
  private readonly nut: GPUBuffer;
  private readonly geo: GPUBuffer;
  private readonly muLamOff: number;
  private readonly red: GPUBuffer;
  /** Closure data; its last vec4's x is the implicit under-relaxation, re-written when SstModel.relax changes. */
  private readonly cell: GPUBuffer;
  private relaxOnGpu: number;
  private readonly solvers: [GpuStencilSolver, GpuStencilSolver];
  private readonly axes: [boolean, boolean, boolean][][] = [[], []];
  private readonly encodeUpdate: (enc: GPUCommandEncoder) => void;
  private readonly o: Required<GpuSstOptions>;
  private updates = 0;

  private constructor(device: GPUDevice, gs: GpuSimplec, sst: SstModel, o: Required<GpuSstOptions>, parts: {
    kw: GPUBuffer; nut: GPUBuffer; geo: GPUBuffer; muLamOff: number; red: GPUBuffer; cell: GPUBuffer; solvers: [GpuStencilSolver, GpuStencilSolver];
    axes: [boolean, boolean, boolean][][]; encodeUpdate: (enc: GPUCommandEncoder) => void;
  }) {
    this.device = device;
    this.gs = gs;
    this.sst = sst;
    this.o = o;
    this.n = sst.flow.g.n;
    this.kw = parts.kw;
    this.nut = parts.nut;
    this.geo = parts.geo;
    this.muLamOff = parts.muLamOff;
    this.red = parts.red;
    this.cell = parts.cell;
    this.relaxOnGpu = sst.relax;
    this.solvers = parts.solvers;
    this.axes = parts.axes;
    this.encodeUpdate = parts.encodeUpdate;
  }

  static async create(device: GPUDevice, gs: GpuSimplec, sst: SstModel, opts: GpuSstOptions = {}): Promise<GpuSst> {
    const o: Required<GpuSstOptions> = { iters: opts.iters ?? 8, tol: opts.tol ?? 1e-4, refreshEvery: opts.refreshEvery ?? 10 };
    const fl = sst.flow, g = fl.g, { nx, ny, nz, n } = g, rho = fl.prob.rho;
    const sh = gs.shared;
    const fluid = fl.prob.fluid;
    // ---- per-cell codes: bit 0 fluid; 2 bits per side (x-, x+, y-, y+, z-, z+) from bit 1:
    // 0 fluid neighbour, 1 wall (solid cell or a wall patch of the box), 2 open box side, 3 fluid
    // neighbour across a periodic wrap (FlowProblem.periodic).
    const codes = new Uint32Array(n);
    const N = [nx, ny, nz];
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!fluid[c]) continue;
          let code = 1;
          const ijk = [i, j, k];
          for (let a = 0; a < 3; a++)
            for (const hi of [0, 1]) {
              const t = ijk[a]! + (hi ? 1 : -1);
              let v: number;
              if ((t < 0 || t >= N[a]!) && fl.per[a]) {
                const nb = [...ijk];
                nb[a] = (t + N[a]!) % N[a]!;
                v = fluid[g.idx(nb[0]!, nb[1]!, nb[2]!)] ? 3 : 1;
              } else if (t < 0 || t >= N[a]!) {
                const side = 2 * a + hi;
                const [r, q, na] = a === 0 ? [j, k, ny] : a === 1 ? [i, k, nx] : [i, j, nx];
                v = fl.sym[side]![r + na * q] === 0 ? 1 : 2;
              } else {
                const nb = [...ijk];
                nb[a] = t;
                v = fluid[g.idx(nb[0]!, nb[1]!, nb[2]!)] ? 0 : 1;
              }
              code |= v << (1 + 2 * (2 * a + hi));
            }
          codes[c] = code;
        }
    // ---- f32 geometry and per-cell data.
    const apr = sst.flow.prob.apert;
    const segs: ArrayLike<number>[] = [g.xc, g.yc, g.zc, g.xf, g.yf, g.zf, g.dx, g.dy, g.dz, sst.y, sst.yw, sst.gWall, sst.muLam, sst.hNormal, ...(apr ?? []), Float32Array.from(fl.status.flatMap((st) => Array.from(st, (v) => (v === 2 ? 1 : 0))))];
    const offs: number[] = [];
    let tot = 0;
    for (const s of segs) { offs.push(tot); tot += s.length; }
    const geoArr = new Float32Array(tot);
    segs.forEach((s, i) => geoArr.set(Array.from(s), offs[i]));
    const OPN = offs[offs.length - 1]!; // 1 on outlet faces (laid out as the velocities): inflow there brings the ambient value
    const [XC, YC, ZC, XF, YF, ZF, DX, DY, DZ, Y, YW, GW, ML, HN] = offs as number[] as [number, number, number, number, number, number, number, number, number, number, number, number, number, number];
    const buf = (len: number) => checkedStorageBuffer(device, Math.max(16, len * 4));
    const geo = buf(tot);
    device.queue.writeBuffer(geo, 0, geoArr);
    const codeB = buf(n);
    device.queue.writeBuffer(codeB, 0, codes);
    const kw = buf(2 * n);
    const kwArr = new Float32Array(2 * n);
    kwArr.set(Float32Array.from(sst.k), 0);
    kwArr.set(Float32Array.from(sst.omega), n);
    device.queue.writeBuffer(kw, 0, kwArr);
    const nut = buf(n);
    device.queue.writeBuffer(nut, 0, Float32Array.from(sst.nut));
    // Per-cell closure data (2 vec4 per cell) plus one vec4 whose x is the k/omega relaxation.
    const cell = checkedStorageBuffer(device, (2 * n + 1) * 16);
    device.queue.writeBuffer(cell, 2 * n * 16, Float32Array.of(sst.relax, 0, 0, 0));
    const red = buf(8);
    const vprev = buf(sh.nv);
    {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(sh.vel, 0, vprev, 0, sh.nv * 4);
      device.queue.submit([enc.finish()]);
    }
    const [V0, V1, V2] = sh.velOff as [number, number, number];
    const C = SST;
    const common = /* wgsl */ `
const NX = ${nx}u; const NY = ${ny}u; const NZ = ${nz}u; const NC = ${n}u;
const RHO = ${f32s(rho)};
const GFORM = ${sst.gForm ? "true" : "false"};
fn isFluid(c: u32) -> bool { return (codes[c] & 1u) != 0u; }
fn side(c: u32, d: u32) -> u32 { return (codes[c] >> (1u + 2u * d)) & 3u; }
fn cen(ax: u32, t: u32) -> f32 { if (ax == 0u) { return geo[${XC}u + t]; } if (ax == 1u) { return geo[${YC}u + t]; } return geo[${ZC}u + t]; }
fn fce(ax: u32, t: u32) -> f32 { if (ax == 0u) { return geo[${XF}u + t]; } if (ax == 1u) { return geo[${YF}u + t]; } return geo[${ZF}u + t]; }
fn dlen(ax: u32, t: u32) -> f32 { if (ax == 0u) { return geo[${DX}u + t]; } if (ax == 1u) { return geo[${DY}u + t]; } return geo[${DZ}u + t]; }
fn stride(ax: u32) -> u32 { return select(select(NX * NY, NX, ax == 1u), 1u, ax == 0u); }
fn muLam(c: u32) -> f32 { return geo[${ML}u + c]; }
fn tanhs(x: f32) -> f32 { return select(tanh(x), 1.0, x > 15.0); }
fn blend(F1: f32, a: f32, b: f32) -> f32 { return F1 * (a - b) + b; }
// F1, F2 (turbulence/sst.ts sstBlend).
fn sstBlend(k: f32, w: f32, y: f32, nu: f32, CD: f32) -> vec2f {
  let sk = sqrt(k);
  let CDp = max(CD, 1e-10);
  let visc = 500.0 * nu / (y * y * w);
  let arg1 = min(min(max(sk / (${f32s(C.betaStar)} * w * y), visc), 4.0 * ${f32s(C.alphaOmega2)} * k / (CDp * y * y)), 10.0);
  let arg2 = min(max(2.0 * sk / (${f32s(C.betaStar)} * w * y), visc), 100.0);
  let a4 = arg1 * arg1 * arg1 * arg1;
  return vec2f(tanhs(a4), tanhs(arg2 * arg2));
}
fn omegaWall(k: f32, nu: f32, yw: f32) -> f32 {
  let vis = 6.0 * nu / (${f32s(C.beta1)} * yw * yw);
  let lg = sqrt(max(k, 0.0)) / (${f32s(CMU25 * KAPPA)} * yw);
  return sqrt(vis * vis + lg * lg);
}`;
    const velFns = /* wgsl */ `
// Face velocity index of cell (i,j,k)'s lower (hi = 0) or upper face along ax.
fn fidx(ax: u32, i: u32, j: u32, k: u32, hi: u32) -> u32 {
  if (ax == 0u) { return ${V0}u + i + hi + (NX + 1u) * (j + NY * k); }
  if (ax == 1u) { return ${V1}u + i + NX * (j + hi + (NY + 1u) * k); }
  return ${V2}u + i + NX * (j + NY * (k + hi));
}
fn ucell(a: u32, q: vec3u) -> f32 { return 0.5 * (vel[fidx(a, q.x, q.y, q.z, 0u)] + vel[fidx(a, q.x, q.y, q.z, 1u)]); }
fn nAxis(ax: u32) -> u32 { return select(select(NZ, NY, ax == 1u), NX, ax == 0u); }
// Neighbour of cell c (coordinate t along ax) towards hi, across a periodic wrap when wrap (side code 3):
// (cell, coordinate, centre distance).
fn nbr(c: u32, t: u32, ax: u32, hi: u32, wrap: bool) -> vec3f {
  let n = nAxis(ax);
  var tn = select(t - 1u, t + 1u, hi == 1u);
  var cn = select(c - stride(ax), c + stride(ax), hi == 1u);
  var d = 0.0;
  if (wrap) {
    tn = select(n - 1u, 0u, hi == 1u);
    cn = select(c + (n - 1u) * stride(ax), c - (n - 1u) * stride(ax), hi == 1u);
    d = 0.5 * (dlen(ax, t) + dlen(ax, tn));
  } else { d = abs(cen(ax, tn) - cen(ax, t)); }
  return vec3f(bitcast<f32>(cn), bitcast<f32>(tn), d);
}`;
    // d phi / d x_b at cell q from the non-uniform three-point difference; walls give `wallV` (0 for
    // no-slip velocity) at the face for velocity, the cell value (zero gradient) for scalars; open
    // box sides are zero gradient.
    const ddx = (name: string, valueAt: string, noSlip: boolean) => /* wgsl */ `
fn ${name}(sel: u32, b: u32, q: vec3u, c: u32) -> f32 {
  let t = q[b];
  let pc = ${valueAt.replace(/Q/g, "q").replace(/CC/g, "c")};
  var pp = pc; var pm = pc;
  var dp = abs(fce(b, t + 1u) - cen(b, t)); var dm = abs(cen(b, t) - fce(b, t));
  let sp = side(c, 2u * b + 1u); let sm = side(c, 2u * b);
  if (sp == 0u || sp == 3u) { let nb = nbr(c, t, b, 1u, sp == 3u); var r = q; r[b] = bitcast<u32>(nb.y); let cn = bitcast<u32>(nb.x); pp = ${valueAt.replace(/Q/g, "r").replace(/CC/g, "cn")}; dp = nb.z; }
  ${noSlip ? "else if (sp == 1u) { pp = 0.0; }" : ""}
  if (sm == 0u || sm == 3u) { let nb = nbr(c, t, b, 0u, sm == 3u); var r = q; r[b] = bitcast<u32>(nb.y); let cn = bitcast<u32>(nb.x); pm = ${valueAt.replace(/Q/g, "r").replace(/CC/g, "cn")}; dm = nb.z; }
  ${noSlip ? "else if (sm == 1u) { pm = 0.0; }" : ""}
  return (dm * dm * (pp - pc) + dp * dp * (pc - pm)) / (dp * dm * (dp + dm));
}`;
    const ddxU = ddx("ddxU", "ucell(sel, Q)", true);
    const ddxS = ddx("ddxS", "kw[sel * NC + CC]", false);
    // g = omega^-1/2 (sel unused), 0 on walls.
    const ddxG = ddx("ddxG", "inverseSqrt(kw[NC + CC])", true);

    // ---- closure: S2, CD, F1 and the per-cell equation data.
    // cell[2c] = (Gamma_k, Gamma_omega, S2, CD); cell[2c+1] = (su_k, sp_k, su_omega, sp_omega).
    const closure = defineKernel(device, {
      label: "sst/closure",
      workgroupSize: WG,
      bindings: {
        geo: { storage: "array<f32>" }, codes: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, stat: { storage: "array<f32>" },
        kw: { storage: "array<f32>" }, cell: { storage: "array<vec4f>", access: "read_write" },
      },
      preamble: common + velFns + ddxU + ddxS + ddxG,
      body: /* wgsl */ `
let c = index;
if (c >= NC) { return; }
if (!isFluid(c)) { cell[2u * c] = vec4f(0.0); cell[2u * c + 1u] = vec4f(0.0); return; }
let q = vec3u(c % NX, (c / NX) % NY, c / (NX * NY));
let d0 = (vel[fidx(0u, q.x, q.y, q.z, 1u)] - vel[fidx(0u, q.x, q.y, q.z, 0u)]) / dlen(0u, q.x);
let d1 = (vel[fidx(1u, q.x, q.y, q.z, 1u)] - vel[fidx(1u, q.x, q.y, q.z, 0u)]) / dlen(1u, q.y);
let d2 = (vel[fidx(2u, q.x, q.y, q.z, 1u)] - vel[fidx(2u, q.x, q.y, q.z, 0u)]) / dlen(2u, q.z);
var s2 = 2.0 * (d0 * d0 + d1 * d1 + d2 * d2);
let a01 = ddxU(0u, 1u, q, c); let a10 = ddxU(1u, 0u, q, c);
s2 += (a01 + a10) * (a01 + a10);
var o2 = (a01 - a10) * (a01 - a10);
if (NZ > 1u) {
  let a02 = ddxU(0u, 2u, q, c); let a20 = ddxU(2u, 0u, q, c);
  let a12 = ddxU(1u, 2u, q, c); let a21 = ddxU(2u, 1u, q, c);
  s2 += (a02 + a20) * (a02 + a20) + (a12 + a21) * (a12 + a21);
  o2 += (a02 - a20) * (a02 - a20) + (a12 - a21) * (a12 - a21);
}
// production rate: S^2, or S Omega (Kato-Launder; rans.ts SstOptions.katoLaunder)
let prod = ${sst.SO ? "sqrt(s2 * o2)" : "s2"};
var dot = ddxS(0u, 0u, q, c) * ddxS(1u, 0u, q, c) + ddxS(0u, 1u, q, c) * ddxS(1u, 1u, q, c);
if (NZ > 1u) { dot += ddxS(0u, 2u, q, c) * ddxS(1u, 2u, q, c); }
let kc = kw[c]; let wc = kw[NC + c];
let CD = 2.0 * ${f32s(C.alphaOmega2)} * dot / wc;
let ml = muLam(c);
let nu = ml / RHO;
let y = geo[${Y}u + c]; let yw = geo[${YW}u + c];
let F = sstBlend(kc, wc, y, nu, CD);
let F1 = F.x;
let sS = sqrt(s2);
let den = max(${f32s(C.a1)} * wc, ${f32s(C.b1)} * F.y * sS);
let nut = ${f32s(C.a1)} * kc / den;
let alphaK = blend(F1, ${f32s(C.alphaK1)}, ${f32s(C.alphaK2)});
let alphaW = blend(F1, ${f32s(C.alphaOmega1)}, ${f32s(C.alphaOmega2)});
let beta = blend(F1, ${f32s(C.beta1)}, ${f32s(C.beta2)});
let gamma = blend(F1, ${f32s(C.gamma1)}, ${f32s(C.gamma2)});
var G = nut * prod;
let GbyNu = min(prod, ${f32s((C.c1 / C.a1) * C.betaStar)} * wc * den);
var kWall = 0.0;
if (yw > 0.0) {
  let sp = sqrt(ucell(0u, q) * ucell(0u, q) + ucell(1u, q) * ucell(1u, q) + ucell(2u, q) * ucell(2u, q));
  let mwr = stat[${sh.muwOff}u + c];
  let muW = select(mwr, ml, mwr < 0.0);
  let utau2 = (muW / RHO) * sp / yw;
  let Glog = utau2 * ${f32s(CMU25)} * sqrt(kc) / (${f32s(KAPPA)} * yw);
  let yplus = ${f32s(CMU25)} * yw * sqrt(kc) / nu;
  let lam = 0.5 * (1.0 + tanh(clamp((yplus - ${f32s(YPLUS_LAM)}) / 2.0, -15.0, 15.0)));
  G = (1.0 - lam) * G + lam * Glog;
  if (!(${sst.wallFn ? "true" : "false"} && yplus > ${f32s(YPLUS_LAM)})) { kWall = ml * geo[${GW}u + c]; }
}
let vol = dlen(0u, q.x) * dlen(1u, q.y) * dlen(2u, q.z);
let Pk = min(G, ${f32s(C.c1 * C.betaStar)} * kc * wc);
let cdT = (1.0 - F1) * CD;
let gamW = ml + RHO * alphaW * nut;
var suW = RHO * vol * (gamma * GbyNu + max(cdT, 0.0));
var spW = RHO * vol * (beta * wc + max(-cdT, 0.0) / wc);
if (GFORM) {
  // g = omega^-1/2 (rans.ts): rho Dg/Dt = div(G grad g) + rho beta/(2g) + rho g^3 B-/2 - 3 G |grad g|^2/g - rho g^3 B+/2.
  let gc = inverseSqrt(wc);
  var dg2 = ddxG(0u, 0u, q, c) * ddxG(0u, 0u, q, c) + ddxG(0u, 1u, q, c) * ddxG(0u, 1u, q, c);
  if (NZ > 1u) { dg2 += ddxG(0u, 2u, q, c) * ddxG(0u, 2u, q, c); }
  let Bp = gamma * GbyNu + max(cdT, 0.0); let Bm = max(-cdT, 0.0);
  // Newton linearisation of rho beta/(2g) and -rho g^3 B+/2 (rans.ts).
  suW = RHO * vol * (beta / gc + gc * gc * gc * Bp + gc * gc * gc * Bm / 2.0);
  spW = vol * (RHO * beta / (2.0 * gc * gc) + 1.5 * RHO * gc * gc * Bp + 3.0 * gamW * dg2 / (gc * gc));
}
cell[2u * c] = vec4f(ml + RHO * alphaK * nut, gamW, s2, CD);
cell[2u * c + 1u] = vec4f(RHO * vol * Pk, RHO * vol * ${f32s(C.betaStar)} * wc + kWall, suW, spW);`,
    });

    // ---- assembly of equation EQ (0 k, 1 omega) into the stencil's fine level + correction rhs.
    const assemble = (eq: 0 | 1, phiIn: number, phiOpen: number) => defineKernel(device, {
      label: `sst/assemble-${eq ? "omega" : "k"}`,
      workgroupSize: WG,
      bindings: {
        geo: { storage: "array<f32>" }, codes: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, kw: { storage: "array<f32>" },
        cell: { storage: "array<vec4f>" },
        ca: { storage: "array<vec4f>", access: "read_write" }, cb: { storage: "array<vec4f>", access: "read_write" }, r: { storage: "array<f32>", access: "read_write" },
      },
      preamble: common + velFns + `\nconst EQ = ${eq}u; const PHIIN = ${f32s(phiIn)}; const PHIOPEN = ${f32s(phiOpen)};
fn gam(c: u32) -> f32 { let v = cell[2u * c]; return select(v.x, v.y, EQ == 1u); }
// The unknown: k, omega, or g = omega^-1/2.
fn val(c: u32) -> f32 { let v = kw[EQ * NC + c]; if (EQ == 1u && GFORM) { return inverseSqrt(v); } return v; }`,
      body: /* wgsl */ `
let c = index;
if (c >= NC) { return; }
if (!isFluid(c)) { ca[c] = vec4f(0.0); cb[c] = vec4f(0.0, 0.0, 1.0, 0.0); r[c] = 0.0; return; }
let q = vec3u(c % NX, (c / NX) % NY, c / (NX * NY));
let phi = val(c);
let src = cell[2u * c + 1u];
var b = select(src.x, src.z, EQ == 1u);
var diag = select(src.y, src.w, EQ == 1u);
var co = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
var off = 0.0;
let gc = gam(c);
for (var d = 0u; d < 6u; d++) {
  let ax = d / 2u; let hi = d & 1u;
  let b1 = select(0u, 1u, ax == 0u); let b2 = select(2u, 1u, ax == 2u);
  let area = dlen(b1, q[b1]) * dlen(b2, q[b2]);
  let fa = fidx(ax, q.x, q.y, q.z, hi);
  // Cut cells (FlowProblem.apert): the open part of the face carries the flux and the diffusion.
  let oa = select(1.0, geo[${apr ? offs[14] : 0}u + fa], ${apr ? "true" : "false"});
  let Fv = RHO * vel[fa] * area * oa;
  let sd = side(c, d);
  if (sd == 0u || sd == 3u) {
    let nb = nbr(c, q[ax], ax, hi, sd == 3u);
    let cn = bitcast<u32>(nb.x);
    let gf = 0.5 * (gc + gam(cn)) * area * oa / nb.z;
    // lower face: inflow F > 0 couples to the neighbour; upper face: inflow is F < 0.
    let inflow = select(max(Fv, 0.0), max(-Fv, 0.0), hi == 1u);
    let outflow = select(max(-Fv, 0.0), max(Fv, 0.0), hi == 1u);
    co[d] = gf + inflow;
    diag += gf + outflow;
    off += co[d] * val(cn);
  } else {
    // Box boundary (or a wall): inflow brings PHIIN, outflow leaves through the diagonal. Walls have Fv = 0.
    let isBox = select(q[ax] == 0u, q[ax] + 1u == select(select(NZ, NY, ax == 1u), NX, ax == 0u), hi == 1u);
    if (isBox && Fv != 0.0) {
      let into = select(Fv, -Fv, hi == 1u);
      if (into > 0.0) { b += into * select(PHIIN, PHIOPEN, geo[${OPN}u + fa] > 0.5); } else { diag -= into; }
    }
  }
}
let yw = geo[${YW}u + c];
let res = b - diag * phi + off;
if (EQ == 1u && yw > 0.0) {
  let big = 1e6 * diag;
  var fv = omegaWall(kw[c], muLam(c) / RHO, yw);
  if (GFORM) { fv = inverseSqrt(fv); }
  r[c] = res + big * (fv - phi);
  diag += big;
} else {
  r[c] = res;
  let ALPHA = cell[2u * NC].x; // the relaxation slot after the per-cell data
  diag += diag * (1.0 - ALPHA) / ALPHA;
}
ca[c] = vec4f(co[0], co[1], co[2], co[3]);
cb[c] = vec4f(co[4], co[5], diag, 0.0);`,
    });

    const applyK = (eq: 0 | 1) => defineKernel(device, {
      label: `sst/apply-${eq}`,
      workgroupSize: WG,
      bindings: { codes: { storage: "array<u32>" }, x: { storage: "array<f32>" }, kw: { storage: "array<f32>", access: "read_write" } },
      body: eq === 1 && sst.gForm ? /* wgsl */ `
if (index >= ${n}u) { return; }
if ((codes[index] & 1u) == 0u) { return; }
let g0 = inverseSqrt(kw[${n}u + index]);
let g = clamp(g0 + x[index], max(g0 / ${f32s(G_RATIO)}, 1e-12), g0 * ${f32s(G_RATIO)});
kw[${n}u + index] = 1.0 / (g * g);` : /* wgsl */ `
if (index >= ${n}u) { return; }
if ((codes[index] & 1u) == 0u) { return; }
kw[${eq * n}u + index] = max(kw[${eq * n}u + index] + x[index], 1e-20);`,
    });

    // ---- nu_t at the new state, mu_eff and the wall-function viscosity into GpuSimplec's block.
    const nutK = defineKernel(device, {
      label: "sst/nut",
      workgroupSize: WG,
      bindings: {
        geo: { storage: "array<f32>" }, codes: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, kw: { storage: "array<f32>" }, cell: { storage: "array<vec4f>" },
        nut: { storage: "array<f32>", access: "read_write" }, stat: { storage: "array<f32>", access: "read_write" },
        red: { storage: "array<atomic<u32>>", access: "read_write" },
      },
      preamble: common + velFns + /* wgsl */ `
// u+ from Spalding's law given Re_P = U yw / nu (turbulence/sst.ts spaldingUPlus): bracketed Newton.
fn spaldingUPlus(reP: f32) -> f32 {
  var lo = 0.0; var hi = sqrt(reP);
  var x = log(${f32s(SPALDING_E)} * hi) / ${f32s(KAPPA)};
  for (var it = 0; it < 3; it++) { x = log(max(${f32s(SPALDING_E)} * reP / x, 1.0001)) / ${f32s(KAPPA)}; }
  x = clamp(x, 1e-3 * hi, hi);
  for (var it = 0; it < 40; it++) {
    let kx = ${f32s(KAPPA)} * x; let ex = exp(kx);
    let F = x + ${f32s(1 / SPALDING_E)} * (ex - 1.0 - kx - kx * kx / 2.0 - kx * kx * kx / 6.0) - reP / x;
    if (F > 0.0) { hi = x; } else { lo = x; }
    let dF = 1.0 + ${f32s(KAPPA / SPALDING_E)} * (ex - 1.0 - kx - kx * kx / 2.0) + reP / (x * x);
    var xn = x - F / dF;
    if (!(xn > lo && xn < hi)) { xn = 0.5 * (lo + hi); }
    if (abs(xn - x) <= 1e-6 * x) { return xn; }
    x = xn;
  }
  return x;
}`,
      body: /* wgsl */ `
let c = index;
if (c >= NC || !isFluid(c)) { return; }
let kc = kw[c]; let wc = kw[NC + c];
let ml = muLam(c);
let nu = ml / RHO;
let cA = cell[2u * c];
let F = sstBlend(kc, wc, geo[${Y}u + c], nu, cA.w);
let nt = ${f32s(C.a1)} * kc / max(${f32s(C.a1)} * wc, ${f32s(C.b1)} * F.y * sqrt(cA.z));
atomicMax(&red[0], bitcast<u32>(abs(nt - nut[c])));
atomicMax(&red[1], bitcast<u32>(nt));
nut[c] = nt;
stat[${sh.muOff}u + c] = ml + RHO * nt;
let yw = geo[${YW}u + c];
if (yw > 0.0) {
  var mw = ml;
  if (${sst.wallFn && sst.wallFnKind === "k" ? "true" : "false"}) {
    let yp = ${f32s(CMU25)} * sqrt(max(kc, 0.0)) * yw / nu;
    if (yp > ${f32s(YPLUS_LAM)}) { mw = ml * yp * ${f32s(KAPPA)} / log(${f32s(SPALDING_E)} * yp); }
  }
  if (${sst.wallFn && sst.wallFnKind === "spalding" ? "true" : "false"}) {
    let q = vec3u(c % NX, (c / NX) % NY, c / (NX * NY));
    let U = sqrt(ucell(0u, q) * ucell(0u, q) + ucell(1u, q) * ucell(1u, q) + ucell(2u, q) * ucell(2u, q));
    let reP = U * yw / nu;
    if (reP > 1e-8) { let x = spaldingUPlus(reP); mw = ml * reP / (x * x); }
  }
  stat[${sh.muwOff}u + c] = mw;
}`,
    });

    // ---- two-layer near-wall eddy viscosity for the momentum equation (SstModel.applyNearWall):
    // within y+ 60 of a wall, mu_eff from the slope of Spalding's law in the nearest wall cell's u_tau.
    const wallCellArr = Uint32Array.from(sst.wallCell, (w) => (w < 0 ? 0xffffffff : w));
    const wcellB = buf(n);
    device.queue.writeBuffer(wcellB, 0, wallCellArr);
    const nearK = defineKernel(device, {
      label: "sst/near-wall",
      workgroupSize: WG,
      bindings: {
        geo: { storage: "array<f32>" }, codes: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, wcell: { storage: "array<u32>" },
        nut: { storage: "array<f32>" }, stat: { storage: "array<f32>", access: "read_write" },
      },
      preamble: common + velFns + /* wgsl */ `
fn spaldingY(u: f32) -> f32 {
  let kx = ${f32s(KAPPA)} * u;
  return u + (exp(kx) - 1.0 - kx - kx * kx / 2.0 - kx * kx * kx / 6.0) * ${f32s(1 / SPALDING_E)};
}
// u+ at y+ by Spalding's law (turbulence/sst.ts spaldingUPlusAt): bracketed Newton.
fn uplusAt(yp: f32) -> f32 {
  if (!(yp > 0.0)) { return 0.0; }
  var lo = 0.0; var hi = yp;
  var x = select(log(${f32s(SPALDING_E)} * yp) / ${f32s(KAPPA)}, yp, yp < 11.0);
  x = min(x, yp);
  for (var it = 0; it < 40; it++) {
    let F = spaldingY(x) - yp;
    if (F > 0.0) { hi = x; } else { lo = x; }
    let kx = ${f32s(KAPPA)} * x;
    let dF = 1.0 + ${f32s(KAPPA / SPALDING_E)} * (exp(kx) - 1.0 - kx - kx * kx / 2.0);
    var xn = x - F / dF;
    if (!(xn > lo && xn < hi)) { xn = 0.5 * (lo + hi); }
    if (abs(xn - x) <= 1e-6 * max(x, 1e-6)) { return xn; }
    x = xn;
  }
  return x;
}`,
      body: /* wgsl */ `
let c = index;
if (c >= NC || !isFluid(c)) { return; }
let w = wcell[c];
if (w == 0xffffffffu) { return; }
let qw = vec3u(w % NX, (w / NX) % NY, w / (NX * NY));
let Uw = sqrt(ucell(0u, qw) * ucell(0u, qw) + ucell(1u, qw) * ucell(1u, qw) + ucell(2u, qw) * ucell(2u, qw));
let mwr = stat[${sh.muwOff}u + w];
let mw = select(mwr, muLam(w), mwr < 0.0);
let ut = sqrt(mw * Uw / (geo[${YW}u + w] * RHO));
let ml = muLam(c);
let nu = ml / RHO;
let yp = ut * geo[${Y}u + c] / nu;
let hp = ut * geo[${HN}u + c] / nu;
if (!(yp < 60.0) || !(hp > 0.0)) { return; }
let lo = select(max(0.0, yp - 0.5 * hp), yp, geo[${YW}u + c] > 0.0);
let hi = yp + 0.5 * hp;
let du = uplusAt(hi) - uplusAt(lo);
var nw = 0.0;
if (du > 0.0) { nw = max(0.0, nu * ((hi - lo) / du - 1.0)); }
let wt = clamp((60.0 - yp) / 30.0, 0.0, 1.0);
stat[${sh.muOff}u + c] = ml + RHO * (wt * min(nw, nut[c]) + (1.0 - wt) * nut[c]);`,
    });

    // ---- QCR2000 (SstModel.qcrForce): the extra stress per cell, then its divergence on the velocity
    // faces (mean of the two cells') into GpuSimplec's body-force slots, drv[4 + face].
    let kQcr: { s: ReturnType<ReturnType<typeof defineKernel>["bind"]>; d: ReturnType<ReturnType<typeof defineKernel>["bind"]> } | null = null;
    if (sst.qcr) {
      const tq = buf(6 * n);
      const ddxT = ddx("ddxT", "tq[sel * NC + CC]", false);
      const qs = defineKernel(device, {
        label: "sst/qcr-stress",
        workgroupSize: WG,
        bindings: { geo: { storage: "array<f32>" }, codes: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, stat: { storage: "array<f32>" }, tq: { storage: "array<f32>", access: "read_write" } },
        preamble: common + velFns + ddxU,
        body: /* wgsl */ `
let c = index;
if (c >= NC) { return; }
for (var p = 0u; p < 6u; p++) { tq[p * NC + c] = 0.0; }
if (!isFluid(c)) { return; }
let q = vec3u(c % NX, (c / NX) % NY, c / (NX * NY));
var G: array<f32, 9>;
G[0] = (vel[fidx(0u, q.x, q.y, q.z, 1u)] - vel[fidx(0u, q.x, q.y, q.z, 0u)]) / dlen(0u, q.x);
G[4] = (vel[fidx(1u, q.x, q.y, q.z, 1u)] - vel[fidx(1u, q.x, q.y, q.z, 0u)]) / dlen(1u, q.y);
G[8] = 0.0;
if (NZ > 1u) { G[8] = (vel[fidx(2u, q.x, q.y, q.z, 1u)] - vel[fidx(2u, q.x, q.y, q.z, 0u)]) / dlen(2u, q.z); }
for (var a = 0u; a < 3u; a++) {
  for (var b = 0u; b < 3u; b++) {
    if (a == b) { continue; }
    if (NZ == 1u && (a == 2u || b == 2u)) { G[3u * a + b] = 0.0; } else { G[3u * a + b] = ddxU(a, b, q, c); }
  }
}
var nrm = 0.0;
for (var m = 0u; m < 9u; m++) { nrm += G[m] * G[m]; }
if (!(nrm > 0.0)) { return; }
nrm = sqrt(nrm);
let mt = stat[${sh.muOff}u + c] - muLam(c);
var pa = array<u32, 6>(0u, 1u, 2u, 0u, 0u, 1u);
var pb = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
for (var p = 0u; p < 6u; p++) {
  let a = pa[p]; let b = pb[p];
  var s = 0.0;
  for (var m = 0u; m < 3u; m++) {
    let Oam = (G[3u * a + m] - G[3u * m + a]) / nrm; let Obm = (G[3u * b + m] - G[3u * m + b]) / nrm;
    s += Oam * mt * (G[3u * b + m] + G[3u * m + b]) + Obm * mt * (G[3u * a + m] + G[3u * m + a]);
  }
  tq[p * NC + c] = -0.3 * s;
}`,
      });
      const [VO1, VO2] = [sh.velOff[1]!, sh.velOff[2]!];
      const PER = fl.per.map((x) => (x ? "true" : "false"));
      const qd = defineKernel(device, {
        label: "sst/qcr-div",
        workgroupSize: WG,
        bindings: { geo: { storage: "array<f32>" }, codes: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, tq: { storage: "array<f32>" }, drv: { storage: "array<f32>", access: "read_write" } },
        preamble: common + velFns + ddxT + /* wgsl */ `
fn perAx(a: u32) -> bool { if (a == 0u) { return ${PER[0]}; } if (a == 1u) { return ${PER[1]}; } return ${PER[2]}; }
fn divA(a: u32, q: vec3u, c: u32) -> f32 {
  var s = 0.0;
  for (var b = 0u; b < select(3u, 2u, NZ == 1u); b++) { s += ddxT(select(a + b + 2u, a, a == b), b, q, c); }
  return s;
}`,
        body: /* wgsl */ `
if (index >= ${sh.nv}u) { return; }
var a = 0u; var f = index;
if (index >= ${VO2}u) { a = 2u; f = index - ${VO2}u; } else if (index >= ${VO1}u) { a = 1u; f = index - ${VO1}u; }
let d0 = NX + select(0u, 1u, a == 0u); let d1 = NY + select(0u, 1u, a == 1u);
var q = vec3u(f % d0, (f / d0) % d1, f / (d0 * d1));
let t = q[a]; let Na = nAxis(a);
var s = 0.0; var w = 0.0;
for (var h = 0u; h < 2u; h++) {
  var u = i32(t) - 1 + i32(h);
  if (perAx(a)) { u = (u + i32(Na)) % i32(Na); } else if (u < 0 || u >= i32(Na)) { continue; }
  var r = q; r[a] = u32(u);
  let c = r.x + NX * (r.y + NY * r.z);
  if (isFluid(c)) { s += divA(a, r, c); w += 1.0; }
}
drv[4u + index] = select(0.0, s / w, w > 0.0);`,
      });
      kQcr = { s: qs.bind({ geo, codes: codeB, vel: sh.vel, stat: sh.stat, tq }), d: qd.bind({ geo, codes: codeB, vel: sh.vel, tq, drv: sh.drv }) };
    }

    const flowChange = defineKernel(device, {
      label: "sst/flow-change",
      workgroupSize: WG,
      bindings: { vel: { storage: "array<f32>" }, vp: { storage: "array<f32>", access: "read_write" }, red: { storage: "array<atomic<u32>>", access: "read_write" } },
      body: /* wgsl */ `
if (index >= ${sh.nv}u) { return; }
let v = vel[index];
atomicMax(&red[2], bitcast<u32>(abs(v - vp[index])));
atomicMax(&red[3], bitcast<u32>(abs(v)));
vp[index] = v;`,
    });

    // ---- assemble once to build the multigrid hierarchies, then the stencil solvers.
    const tmp = [0, 1].map(() => ({ a: checkedStorageBuffer(device, 16 * n), b: checkedStorageBuffer(device, 16 * n), r: buf(n) }));
    const kClosure = closure.bind({ geo, codes: codeB, vel: sh.vel, stat: sh.stat, kw, cell });
    const asmK = [assemble(0, sst.kIn, sst.kOpen), assemble(1, sst.gForm ? sst.wIn ** -0.5 : sst.wIn, sst.gForm ? sst.wIn ** -0.5 : sst.wIn)] as const;
    {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      kClosure.runLinear(pass, n);
      for (const eq of [0, 1] as const) asmK[eq].bind({ geo, codes: codeB, vel: sh.vel, kw, cell, ca: tmp[eq]!.a, cb: tmp[eq]!.b, r: tmp[eq]!.r }).runLinear(pass, n);
      pass.end();
      device.queue.submit([enc.finish()]);
    }
    const axes: [boolean, boolean, boolean][][] = [[], []];
    const solvers = [] as unknown as [GpuStencilSolver, GpuStencilSolver];
    for (const eq of [0, 1] as const) {
      const L = await GpuSst.fineLevel(device, tmp[eq]!.a, tmp[eq]!.b, nx, ny, nz);
      if (fl.per.some((x) => x)) L.periodic = fl.per; // the solver's fine level couples the wrap neighbours
      solvers[eq] = new GpuStencilSolver(device, GpuSst.hierarchy(L, axes[eq]!), { smoother: "rbgs", sweeps: 2, coarseSweeps: 8 });
      tmp[eq]!.a.destroy(); tmp[eq]!.b.destroy(); tmp[eq]!.r.destroy();
    }
    const kAsm = ([0, 1] as const).map((eq) => asmK[eq].bind({ geo, codes: codeB, vel: sh.vel, kw, cell, ca: solvers[eq].coef[0]!.a, cb: solvers[eq].coef[0]!.b, r: solvers[eq].r }));
    const kApply = ([0, 1] as const).map((eq) => applyK(eq).bind({ codes: codeB, x: solvers[eq].x, kw }));
    const kNut = nutK.bind({ geo, codes: codeB, vel: sh.vel, kw, cell, nut, stat: sh.stat, red });
    const kNear = sst.nearWall && sst.wallFn ? nearK.bind({ geo, codes: codeB, vel: sh.vel, wcell: wcellB, nut, stat: sh.stat }) : null;
    const kFlow = flowChange.bind({ vel: sh.vel, vp: vprev, red });
    const encodeUpdate = (enc: GPUCommandEncoder) => {
      enc.clearBuffer(red);
      let pass = enc.beginComputePass();
      kFlow.runLinear(pass, sh.nv);
      kClosure.runLinear(pass, n);
      kAsm[0]!.runLinear(pass, n);
      pass.end();
      solvers[0].encodeBicgstab(enc, o.iters, o.tol);
      pass = enc.beginComputePass();
      kApply[0]!.runLinear(pass, n);
      kAsm[1]!.runLinear(pass, n);
      pass.end();
      solvers[1].encodeBicgstab(enc, o.iters, o.tol);
      pass = enc.beginComputePass();
      kApply[1]!.runLinear(pass, n);
      kNut.runLinear(pass, n);
      kNear?.runLinear(pass, n);
      pass.end();
      if (kQcr) {
        pass = enc.beginComputePass();
        kQcr.s.runLinear(pass, n);
        pass.end();
        pass = enc.beginComputePass();
        kQcr.d.runLinear(pass, sh.nv);
        pass.end();
      }
    };
    return new GpuSst(device, gs, sst, o, { kw, nut, geo, muLamOff: ML, red, cell, solvers, axes, encodeUpdate });
  }

  private static async fineLevel(device: GPUDevice, a: GPUBuffer, b: GPUBuffer, nx: number, ny: number, nz: number): Promise<Level> {
    const n = nx * ny * nz;
    const [A, B] = (await readBuffers(device, [{ buffer: a, byteLength: 16 * n }, { buffer: b, byteLength: 16 * n }])) as [Float32Array, Float32Array];
    return unpackLevel(A, B, nx, ny, nz);
  }

  /** Multigrid levels of L, the coarsening decisions recorded on the first build and replayed after. */
  private static hierarchy(L: Level, log: [boolean, boolean, boolean][]): Level[] {
    const first = log.length === 0, semi0 = strengthSemi(0.25);
    return buildMg(L, {
      coarse: "series", coarsest: 64,
      semi: (Lv, depth) => {
        if (first) log[depth] = semi0(Lv);
        return log[depth]!;
      },
    }).levels;
  }

  /** One SST update on the flow solver's current velocities (see the file comment). */
  async update(): Promise<GpuSstUpdate> {
    if (this.sst.relax !== this.relaxOnGpu) {
      this.device.queue.writeBuffer(this.cell, 2 * this.n * 16, Float32Array.of(this.sst.relax));
      this.relaxOnGpu = this.sst.relax;
    }
    const enc = this.device.createCommandEncoder();
    this.encodeUpdate(enc);
    this.device.queue.submit([enc.finish()]);
    const [red] = (await readBuffers(this.device, [{ buffer: this.red, byteLength: 16 }])) as [Float32Array];
    this.updates++;
    if (this.updates % this.o.refreshEvery === 0) await this.refreshCoarse();
    const [dmax, nmax, dv, vmax] = [red[0]!, red[1]!, red[2]!, red[3]!];
    return { dNut: nmax > 0 ? dmax / nmax : 0, nutMax: nmax, du: vmax > 0 ? dv / vmax : 0 };
  }

  private async refreshCoarse(): Promise<void> {
    const g = this.sst.flow.g;
    for (const eq of [0, 1] as const) {
      const s = this.solvers[eq];
      const L = await GpuSst.fineLevel(this.device, s.coef[0]!.a, s.coef[0]!.b, g.nx, g.ny, g.nz);
      const levels = GpuSst.hierarchy(L, this.axes[eq]!);
      for (let l = 1; l < levels.length; l++) s.updateLevel(l, levels[l]!);
    }
  }

  /** Iterations and final relative residual of the last k and omega (or g) solves (diagnostics). */
  async solveStats(): Promise<{ iterations: number; rel: number }[]> {
    const out: { iterations: number; rel: number }[] = [];
    for (const sv of this.solvers) {
      const [sc] = (await readBuffers(this.device, [{ buffer: sv.sc, byteLength: S.COUNT * 4 }])) as [Float32Array];
      out.push({ iterations: sc[S.ITER]!, rel: Math.sqrt(sc[S.RR]! / sc[S.BB]!) });
    }
    return out;
  }

  /** Re-uploads SstModel.muLam (after a mu(T) update on the CPU). */
  uploadMuLam(): void {
    this.device.queue.writeBuffer(this.geo, this.muLamOff * 4, Float32Array.from(this.sst.muLam));
  }

  /** Copies k, omega and nu_t into the SstModel, and mu_eff and the wall-shear viscosity into the
   *  FlowSolver (for its f64 projection, the energy equation's turbulent conductivity, output). */
  async download(): Promise<void> {
    const n = this.n, sh = this.gs.shared;
    const [kw, nut, st] = (await readBuffers(this.device, [
      { buffer: this.kw, byteLength: 8 * n },
      { buffer: this.nut, byteLength: 4 * n },
      { buffer: sh.stat, byteLength: (sh.muwOff + n) * 4 },
    ])) as [Float32Array, Float32Array, Float32Array];
    const s = this.sst, fl = s.flow;
    for (let c = 0; c < n; c++) {
      s.k[c] = kw[c]!;
      s.omega[c] = kw[n + c]!;
      s.nut[c] = nut[c]!;
      if (!fl.prob.fluid[c]) continue;
      fl.mu[c] = st[sh.muOff + c]!;
      s.nutMom[c] = (fl.mu[c]! - s.muLam[c]!) / fl.prob.rho;
      const w = st[sh.muwOff + c]!;
      fl.muWall[c] = w < 0 ? NaN : w;
    }
  }

  destroy(): void {
    this.kw.destroy(); this.nut.destroy(); this.geo.destroy(); this.red.destroy();
  }
}
