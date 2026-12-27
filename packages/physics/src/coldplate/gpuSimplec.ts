// GPU SIMPLEC (f32, WebGPU): the FlowSolver's discretisation evaluated per face on the GPU, with the
// whole outer iteration resident -- momentum assembly and red-black Gauss-Seidel per component, mass
// imbalance, the pressure-correction operator, a CG solve on the GPU multigrid (gpuStencil.ts), and
// the velocity / pressure corrections -- so several outer iterations go in one submission and the CPU
// only reads residual partial sums now and then.
//
// Geometry is not stored per face: every kernel recomputes it from the tensor-grid coordinates and the
// fluid mask (constants and small arrays baked into the shader), exactly as FlowSolver.momentum does,
// so memory is a few floats per face. The pressure multigrid's fine level is rebuilt on the GPU every
// outer iteration (from the current d coefficients); its coarse levels come from the CPU hierarchy and
// are refreshed every `refreshEvery` outer iterations -- a stale coarse level only weakens the
// preconditioner, the CG still solves the current operator.
//
// Precision: f32 throughout, so the residuals floor near 1e-6. `finish()` copies the state back to the
// f64 FlowSolver and makes one f64 projection, so the face mass fluxes the energy equation uses are
// conservative to round-off.

import { defineKernel, readBuffers } from "webgpu-compute-kit";
import { schemeFlag, type FlowSolver } from "./flow.js";
import { buildMg, strengthSemi, type Level } from "../stencil/mg.js";
import { checkedStorageBuffer, GpuStencilSolver } from "../stencil/gpuStencil.js";

const WG = 256;
const MAXG = 1024;

export interface GpuSimplecOptions {
  alphaU?: number;
  alphaP?: number;
  central?: number;
  /** Momentum convection scheme (default "linearUpwind"; see flow.ts schemeFlag). */
  scheme?: "vanleer" | "central" | "linearUpwind";
  /** Red-black Gauss-Seidel sweep pairs per momentum component and outer iteration. */
  momentumSweeps?: number;
  /** Pressure-correction CG: relative tolerance and iteration budget per outer iteration. */
  pTol?: number;
  pIters?: number;
  /** Outer iterations per submission (residuals are read after each). */
  batch?: number;
  /** Rebuild the pressure multigrid's coarse levels every this many outer iterations. */
  refreshEvery?: number;
  /** Time step, s, for time-accurate (implicit Euler) stepping with `step()`; 0 (default) = steady.
   *  The rho V / dt term enters the momentum diagonal and, through d = A / (a_P - sum a_nb), the
   *  pressure correction (transient SIMPLEC). */
  dt?: number;
  /** Time scheme of `step()`: "euler" (implicit Euler, default) or "bdf2" (second-order backward
   *  differencing, OpenFOAM's `backward`; the first step after construction or setDt is Euler). */
  timeScheme?: "euler" | "bdf2";
}

export interface GpuFlowResult {
  outer: number;
  converged: boolean;
  /** Stopped at the f32 floor (no 10% improvement over `stall` iterations). */
  floor: boolean;
  history: [number, number][];
  /** Scaled mass residual before / after the f64 projection. */
  projection?: [number, number];
}

const f32s = (x: number) => {
  const s = Math.fround(x).toString();
  return /[.eE]/.test(s) ? s : s + ".0";
};

export class GpuSimplec {
  readonly cpu: FlowSolver;
  private readonly device: GPUDevice;
  private readonly o: Required<GpuSimplecOptions>;
  private readonly stat: GPUBuffer;
  private readonly vel: GPUBuffer;
  /** Velocities at the previous time level (time-accurate stepping). */
  private readonly vold: GPUBuffer;
  /** Velocities two time levels back (BDF2). */
  private readonly vold2: GPUBuffer;
  /** Steps since the history was last reset (BDF2 needs two old levels). */
  private steps = 0;
  private readonly bdfOff: number;
  private readonly nv: number;
  private readonly p: GPUBuffer;
  /** Copies of vel, p and the drive at the start of a steady solve, restored when it diverges. */
  private readonly saved: [GPUBuffer, GPUBuffer, GPUBuffer];
  private readonly dco: GPUBuffer;
  private readonly part: GPUBuffer;
  /** Streamwise-periodic drive: [gradP, last change of gradP] (FlowProblem.drive). */
  private readonly drv: GPUBuffer;
  private readonly stencil: GpuStencilSolver;
  private readonly axesLog: [boolean, boolean, boolean][] = [];
  private readonly muOff: number;
  private readonly idtOff: number;
  private readonly rlxOff: number;
  private readonly muwOff: number;
  private coarseStale = false;
  private readonly velOff: number[];
  private readonly nfs: number[];
  private readonly groups: number[];
  private readonly encodeOuter: (enc: GPUCommandEncoder) => void;
  /** Debug: encodes component a's assembly only; `coefBuf` is its output. */
  readonly encodeAssemble: (enc: GPUCommandEncoder, a: number) => void;
  readonly coefBuf: GPUBuffer;
  private readonly mScale: number;

  constructor(device: GPUDevice, cpu: FlowSolver, opts: GpuSimplecOptions = {}) {
    this.device = device;
    this.cpu = cpu;
    const o = (this.o = {
      alphaU: opts.alphaU ?? 0.8, alphaP: opts.alphaP ?? 1, central: opts.central ?? 1, scheme: opts.scheme ?? "linearUpwind",
      momentumSweeps: opts.momentumSweeps ?? 3, pTol: opts.pTol ?? 1e-2, pIters: opts.pIters ?? 8, batch: opts.batch ?? 10, refreshEvery: opts.refreshEvery ?? 100,
      dt: opts.dt ?? 0, timeScheme: opts.timeScheme ?? "euler",
    });
    const g = cpu.g;
    const { nx, ny, nz, n } = g;
    const fd = cpu.fd;
    const nfs = (this.nfs = fd.map((d) => d[0] * d[1] * d[2]));
    this.groups = [...nfs, 0].map((m) => Math.max(1, Math.min(MAXG, Math.ceil(m / WG))));
    // ---- static f32 data: coordinates, spacings, viscosity, outlet pressures, wall velocities.
    const segs: ArrayLike<number>[] = [g.xc, g.yc, g.zc, g.dx, g.dy, g.dz, cpu.mu, ...cpu.pOut.map((a) => a.map((v) => (Number.isNaN(v) ? 0 : v))), ...cpu.wallVel, Float64Array.of(o.dt > 0 ? 1 / o.dt : 0), cpu.muWall.map((v) => (Number.isNaN(v) ? -1 : v)), (!cpu.prob.apert && cpu.prob.wallDist) || new Float32Array(6 * g.n), ...(cpu.prob.apert ?? []), ...(cpu.porD && cpu.porF ? [cpu.porD, cpu.porF] : []), ...cpu.pTotal, Float64Array.of(0), Float64Array.of(o.alphaU, o.central)];
    const offs: number[] = [];
    let tot = 0;
    for (const s of segs) { offs.push(tot); tot += s.length; }
    const statArr = new Float32Array(tot);
    segs.forEach((s, i) => statArr.set(s, offs[i]));
    const [XC, YC, ZC, DX, DY, DZ, MU] = offs as [number, number, number, number, number, number, number];
    this.muOff = MU;
    const PO = offs[7]!; // pOut of component 0; components follow contiguously (same layout as vel)
    const WV = offs.slice(10, 16);
    const IDT = (this.idtOff = offs[16]!); // 1 / dt (0 = steady), rewritten by setDt
    const MUW = (this.muwOff = offs[17]!); // wall-shear viscosity per cell (-1 = use mu)
    const WD = offs[18]!; // cut-cell wall distances, 6 per cell (0 = wall on the cell face)
    // Cut-cell apertures (FlowProblem.apert), laid out as vel; HAS_AP 0: every face fully open.
    const hasAp = !!cpu.prob.apert, APO = hasAp ? offs[19]! : 0;
    // Porous zones (FlowProblem.porous): Darcy d and Forchheimer f per cell and axis.
    const hasPor = !!cpu.porD, PDO = hasPor ? offs[hasAp ? 22 : 19]! : 0, PFO = hasPor ? offs[hasAp ? 23 : 20]! : 0;
    const PT = offs[offs.length - 5]!; // 1 on totalPressure outlet faces (flow.ts pTotal), laid out as vel
    const BDF = (this.bdfOff = offs[offs.length - 2]!); // BDF2 weight: 0 implicit Euler, 1 second-order backward
    const RLX = (this.rlxOff = offs[offs.length - 1]!); // momentum relaxation alphaU, deferred-correction weight (solve() backs them off)
    // ---- flags (u32): fluid per cell, face status per component, side codes.
    const fsegs: ArrayLike<number>[] = [cpu.prob.fluid, ...cpu.status, ...cpu.sym];
    const foffs: number[] = [];
    let ftot = 0;
    for (const s of fsegs) { foffs.push(ftot); ftot += s.length; }
    const flagArr = new Uint32Array(ftot);
    fsegs.forEach((s, i) => flagArr.set(Array.from(s), foffs[i]));
    const FL = foffs[0]!, SO = foffs.slice(1, 4), SY = foffs.slice(4, 10);
    const velOff = (this.velOff = [0, nfs[0]!, nfs[0]! + nfs[1]!]);
    const nv = velOff[2]! + nfs[2]!;
    const buf = (len: number) => checkedStorageBuffer(device, Math.max(16, len * 4));
    this.stat = buf(tot);
    device.queue.writeBuffer(this.stat, 0, statArr);
    const flags = buf(ftot);
    device.queue.writeBuffer(flags, 0, flagArr);
    this.vel = buf(nv);
    this.vold = buf(nv);
    this.vold2 = buf(nv);
    this.nv = nv;
    this.p = buf(2 * n);
    this.saved = [buf(nv), buf(2 * n), buf(4)];
    this.dco = buf(nv);
    const maxNf = Math.max(...nfs);
    const coef = (this.coefBuf = checkedStorageBuffer(device, maxNf * 32));
    const G = Math.max(...this.groups);
    this.part = checkedStorageBuffer(device, 4 * G * 16);
    // drv[0] the drive's gradP, drv[1] its last step; drv[4 + velocity index] the body force (flow.bodyForce).
    this.drv = checkedStorageBuffer(device, 16 + 4 * nv);
    this.upload();
    this.mScale = cpu.massScale();

    // ---- pressure multigrid: hierarchy from the CPU operator with initial d coefficients.
    const limited = schemeFlag(o.scheme);
    for (let a = 0; a < 3; a++) cpu.momentum(a, o.alphaU, o.central, 0, limited);
    this.dtD();
    const levels = this.buildLevels();
    this.stencil = new GpuStencilSolver(device, levels, { smoother: "rbgs", sweeps: 2, coarseSweeps: 8, batch: o.pIters, maxIter: o.pIters });
    const [i0, i1, j0, j1, k0, k1] = cpu.box;
    const BNX = i1 - i0, BNY = j1 - j0, BNZ = k1 - k0, BN = BNX * BNY * BNZ;
    let pin = 0xffffffff;
    if (!cpu.hasOutlet) {
      outer: for (let k = 0; k < BNZ; k++) for (let j = 0; j < BNY; j++) for (let i = 0; i < BNX; i++) if (cpu.prob.fluid[g.idx(i + i0, j + j0, k + k0)]) { pin = i + BNX * (j + BNY * k); break outer; }
    }

    // ---- shared WGSL.
    const N = [nx, ny, nz];
    const per = cpu.per;
    const perW = /* wgsl */ `
const PX = ${per[0]}; const PY = ${per[1]}; const PZ = ${per[2]};
fn perAx(ax: u32) -> bool { return select(select(PZ, PY, ax == 1u), PX, ax == 0u); }`;
    const dr = cpu.prob.drive;
    const DRIVE = dr ? dr.axis : 3;
    const common = /* wgsl */ `
const NX = ${nx}u; const NY = ${ny}u; const NZ = ${nz}u;
const RHO = ${f32s(cpu.prob.rho)};
fn cidx(i: u32, j: u32, k: u32) -> u32 { return i + NX * (j + NY * k); }
fn ccen(ax: u32, i: u32) -> f32 { if (ax == 0u) { return stat[${XC}u + i]; } if (ax == 1u) { return stat[${YC}u + i]; } return stat[${ZC}u + i]; }
fn dl(ax: u32, i: u32) -> f32 { if (ax == 0u) { return stat[${DX}u + i]; } if (ax == 1u) { return stat[${DY}u + i]; } return stat[${DZ}u + i]; }
fn nAx(ax: u32) -> u32 { return select(select(NZ, NY, ax == 1u), NX, ax == 0u); }
fn fluid(c: u32) -> bool { return flags[${FL}u + c] != 0u; }
const HAS_AP = ${hasAp ? 1 : 0}u;
// Open fraction of velocity face v (index into vel): 1 without cut-cell apertures.
fn apv(v: u32) -> f32 { if (HAS_AP == 0u) { return 1.0; } return stat[${APO}u + v]; }`;
    const tree = /* wgsl */ `
var<workgroup> red: array<vec4f, ${WG}>;
fn treeSum(li: u32, v: vec4f) -> vec4f {
  red[li] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) { red[li] = red[li] + red[li + s]; }
    workgroupBarrier();
  }
  return red[0];
}`;
    const compConsts = (a: number) => {
      const [d0, d1, d2] = fd[a]!;
      const b1 = a === 0 ? 1 : 0, b2 = a === 2 ? 1 : 2;
      return /* wgsl */ `
const A = ${a}u; const B1 = ${b1}u; const B2 = ${b2}u;
const D0 = ${d0}u; const D1 = ${d1}u; const D2 = ${d2}u; const NF = ${nfs[a]}u; const NA = ${N[a]}u;
const VA = ${velOff[a]}u; const SA = ${SO[a]}u;
const VB1 = ${velOff[b1]}u; const E0B1 = ${fd[b1]![0]}u; const E1B1 = ${fd[b1]![1]}u;
const VB2 = ${velOff[b2]}u; const E0B2 = ${fd[b2]![0]}u; const E1B2 = ${fd[b2]![1]}u;
fn strideA(ax: u32) -> u32 { return select(select(D0 * D1, D0, ax == 1u), 1u, ax == 0u); }
fn fdimA(ax: u32) -> u32 { return select(select(D2, D1, ax == 1u), D0, ax == 0u); }
fn coordA(f: u32, ax: u32) -> u32 { if (ax == 0u) { return f % D0; } if (ax == 1u) { return (f / D0) % D1; } return f / (D0 * D1); }
${perW}
// Face of this component next to f along ax (dir +-1), across a periodic wrap; 0xffffffff off the domain.
fn nbA(f: u32, ax: u32, dir: i32) -> u32 {
  let co = i32(coordA(f, ax));
  var n = i32(fdimA(ax));
  if (perAx(ax) && ax == A) { n = i32(NA); }
  var c2 = co + dir;
  if (perAx(ax)) { c2 = (c2 + n) % n; } else if (c2 < 0 || c2 >= n) { return 0xffffffffu; }
  return u32(i32(f) + (c2 - co) * i32(strideA(ax)));
}`;
    };

    // ---- momentum assembly + relaxation (one kernel per component).
    const assembleK = [0, 1, 2].map((a) =>
      defineKernel(device, {
        label: `simplec/assemble-${a}`,
        workgroupSize: WG,
        bindings: {
          stat: { storage: "array<f32>" }, flags: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, p: { storage: "array<vec2f>" },
          vold: { storage: "array<f32>" }, vold2: { storage: "array<f32>" }, drv: { storage: "array<f32>" },
          coef: { storage: "array<vec4f>", access: "read_write" }, dco: { storage: "array<f32>", access: "read_write" }, part: { storage: "array<vec4f>", access: "read_write" },
        },
        preamble: common + compConsts(a) + tree + /* wgsl */ `
const LIMITED = ${limited === "lu" ? 2 : limited ? 1 : 0}u;
const CLOSED_CONV = ${cpu.closedFaceConvection ? 1 : 0}u;
fn invDt() -> f32 { return stat[${IDT}u]; }
fn ALPHA() -> f32 { return stat[${RLX}u]; }
fn CENTRAL() -> f32 { return stat[${RLX + 1}u]; }
const GROUPS = ${this.groups[a]}u; const SLOT = ${a}u;
fn mu(c: u32) -> f32 { return stat[${MU}u + c]; }
// Cut-cell wall distance from cell c's centre along direction o (2 axis + (1 if +)), or h (wall on the face).
fn wdist(c: u32, o: u32, h: f32) -> f32 { let w = stat[${WD}u + 6u * c + o]; return select(h, w, w > 0.0); }
fn muw(c: u32) -> f32 { let w = stat[${MUW}u + c]; return select(w, mu(c), w < 0.0); }
fn velBi(bi: u32, q: vec3u) -> u32 {
  if (bi == 0u) { return VB1 + q.x + E0B1 * (q.y + E1B1 * q.z); }
  return VB2 + q.x + E0B2 * (q.y + E1B2 * q.z);
}
fn velB(bi: u32, q: vec3u) -> f32 { return vel[velBi(bi, q)]; }
// Cut cells (flow.ts phiEdge / shift): open fraction of the CV face at b-face index tE, 1 on the box sides.
fn phiEdge(bi: u32, ijk: vec3u, t: u32, hasL: bool, hasU: bool, wL: f32, wU: f32, tE: u32, Nb: u32) -> f32 {
  if (HAS_AP == 0u) { return 1.0; }
  let b = select(B2, B1, bi == 0u);
  var tw = tE;
  if (perAx(b)) { tw = tE % Nb; } else if (tE == 0u || tE >= Nb) { return 1.0; }
  var q = ijk; q[b] = tw;
  var o = 0.0;
  if (hasL) { q[A] = select(t - 1u, NA - 1u, t == 0u); o += apv(velBi(bi, q)) * wL; }
  if (hasU) { q[A] = t; o += apv(velBi(bi, q)) * wU; }
  return o / (wL + wU);
}
// Shift of a node's open-part centre along b, (1 - A) h / 2 towards the more open side.
fn shiftB(bi: u32, ijk: vec3u, t: u32, hasL: bool, hasU: bool, wL: f32, wU: f32, tN: u32, Nb: u32, Ap: f32) -> f32 {
  if (HAS_AP == 0u || Ap >= 1.0) { return 0.0; }
  let b = select(B2, B1, bi == 0u);
  return 0.5 * (1.0 - Ap) * dl(b, tN) * (phiEdge(bi, ijk, t, hasL, hasU, wL, wU, tN + 1u, Nb) - phiEdge(bi, ijk, t, hasL, hasU, wL, wU, tN, Nb));
}
// The velocity convection carries from face g read along axis ax (flow.ts uConv): its own, except on a
// face closed by a cut wall -- seen across, the mean of its open neighbours along A; seen along A, of its
// open neighbours across.
fn openV(q: u32, s: ptr<function, vec2f>) {
  if (q != 0xffffffffu) { if (flags[SA + q] != 1u && apv(VA + q) > 0.0) { (*s) += vec2f(vel[VA + q], 1.0); } }
}
fn uConv(g: u32, ax: u32) -> f32 {
  if (CLOSED_CONV == 0u || HAS_AP == 0u || flags[SA + g] != 1u || apv(VA + g) > 0.0) { return vel[VA + g]; }
  var s = vec2f(0.0);
  if (ax == A) { openV(nbA(g, B1, -1), &s); openV(nbA(g, B1, 1), &s); openV(nbA(g, B2, -1), &s); openV(nbA(g, B2, 1), &s); }
  else { openV(nbA(g, A, -1), &s); openV(nbA(g, A, 1), &s); }
  return select(0.0, s.x / s.y, s.y > 0.0);
}
fn dcf(f: u32, nbF: u32, dir: i32, ax: u32, Fo: f32, lin: f32) -> f32 {
  let up = select(nbF, f, Fo >= 0.0);
  let dn = select(f, nbF, Fo >= 0.0);
  if (LIMITED == 0u) { return lin - uConv(up, ax); }
  let step = select(dir, -dir, Fo >= 0.0);
  let far = nbA(up, ax, step);
  if (LIMITED == 2u && far != 0xffffffffu && (flags[SA + far] == 1u || flags[SA + dn] == 1u)) { return lin - uConv(up, ax); } // flow.ts dc
  if (far == 0xffffffffu) { return 0.0; }
  let dTu = uConv(up, ax) - uConv(far, ax);
  let dTd = uConv(dn, ax) - uConv(up, ax);
  if (LIMITED == 2u) { return 0.25 * (dTu + dTd); } // linear upwind (flow.ts schemeFlag)
  return select(0.0, dTu * dTd / (dTu + dTd), dTu * dTd > 0.0);
}
const HAS_POR = ${hasPor ? 1 : 0}u;
// Porous resistance per unit volume of cell c for this component (flow.ts porR): mu d + rho |U| f / 2.
fn porR(c: u32) -> f32 {
  let d = stat[${PDO}u + 3u * c + A]; let fo = stat[${PFO}u + 3u * c + A];
  if (d == 0.0 && fo == 0.0) { return 0.0; }
  let i = c % NX; let j = (c / NX) % NY; let k = c / (NX * NY);
  let uu = 0.5 * (vel[${velOff[0]}u + i + (NX + 1u) * (j + NY * k)] + vel[${velOff[0]}u + i + 1u + (NX + 1u) * (j + NY * k)]);
  let vv = 0.5 * (vel[${velOff[1]}u + i + NX * (j + (NY + 1u) * k)] + vel[${velOff[1]}u + i + NX * (j + 1u + (NY + 1u) * k)]);
  let ww = 0.5 * (vel[${velOff[2]}u + c] + vel[${velOff[2]}u + c + NX * NY]);
  return mu(c) * d + 0.5 * RHO * fo * sqrt(uu * uu + vv * vv + ww * ww);
}
fn nbIndex(f: u32, m: u32) -> u32 {
  let ax = select(select(B2, B1, m / 2u == 1u), A, m / 2u == 0u);
  return nbA(f, ax, select(-1, 1, (m & 1u) == 1u));
}
const DRIVE = ${DRIVE}u;`,
        body: /* wgsl */ `
var acc = vec4f(0.0);
for (var f = gid.x; f < NF; f += GROUPS * ${WG}u) {
  let st0 = flags[SA + f];
  if (st0 == 1u) { coef[2u * f] = vec4f(0.0); coef[2u * f + 1u] = vec4f(0.0); dco[VA + f] = 0.0; continue; }
  var ijk = vec3u(f % D0, (f / D0) % D1, f / (D0 * D1));
  let t = ijk[A];
  let hasL = t > 0u || perAx(A);
  let hasU = t < NA;
  let tL = select(t - 1u, NA - 1u, t == 0u); // the cell below, across the wrap on a periodic axis
  var cellL = 0u; var cellU = 0u; var wL = 0.0; var wU = 0.0;
  if (hasL) { var q = ijk; q[A] = tL; cellL = cidx(q.x, q.y, q.z); wL = 0.5 * dl(A, tL); }
  if (hasU) { cellU = cidx(ijk.x, ijk.y, ijk.z); wU = 0.5 * dl(A, t); }
  let ext = wL + wU;
  let w1 = dl(B1, ijk[B1]);
  let w2 = dl(B2, ijk[B2]);
  let Aa = w1 * w2;
  var ap = 0.0; var src = 0.0;
  var nb = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var muF = 0.0;
  if (hasL && hasU) { muF = 0.5 * (mu(cellL) + mu(cellU)); } else if (hasL) { muF = mu(cellL); } else { muF = mu(cellU); }
  var muFW = 0.0;
  if (hasL && hasU) { muFW = 0.5 * (muw(cellL) + muw(cellU)); } else if (hasL) { muFW = muw(cellL); } else { muFW = muw(cellU); }
  let uf = vel[VA + f];
  let Af = apv(VA + f);
  for (var side = 0u; side < 2u; side++) {
    if ((side == 0u && !hasL) || (side == 1u && !hasU)) { continue; }
    let sg = select(1, -1, side == 0u);
    let nbF = nbA(f, A, sg);
    let cellC = select(cellU, cellL, side == 0u);
    let unb = vel[VA + nbF];
    let uc = 0.5 * (uf + unb);
    // Cut cells (flow.ts): mass flux from the two face fluxes, open area their mean open fraction.
    let An = apv(VA + nbF);
    let Fo = RHO * select(uc, 0.5 * (Af * uf + An * unb), HAS_AP == 1u) * Aa * f32(sg);
    let dC = dl(A, select(t, tL, side == 0u));
    var Dd = mu(cellC) * Aa * select(1.0, 0.5 * (Af + An), HAS_AP == 1u) / dC;
    if (HAS_AP == 0u && flags[SA + nbF] == 1u) { Dd = mu(cellC) * Aa / (0.5 * dC + wdist(cellC, 2u * A + side, 0.5 * dC)); } // cut-cell wall (flow.ts)
    let cv = Dd + max(-Fo, 0.0);
    ap += cv;
    let fixedN = flags[SA + nbF] == 1u;
    if (fixedN) { src += select(cv * unb, Dd * unb + max(-Fo, 0.0) * uConv(nbF, A), CLOSED_CONV == 1u && HAS_AP == 1u); } else { nb[side] = cv; }
    src -= CENTRAL() * Fo * dcf(f, nbF, sg, A, Fo, select(uc, 0.5 * (uf + uConv(nbF, A)), fixedN));
  }
  // Pressure force (p_L - p_U) A from the hi + lo pairs (the outlet's boundary pressure stands in for
  // the missing cell): differences first, so the f32 sum keeps the small late corrections.
  let pb = stat[${PO}u + VA + f];
  if (stat[${PT}u + VA + f] > 0.5 && select(uf > 0.0, uf < 0.0, hasL)) { ap += 0.5 * RHO * abs(uf) * Aa; } // inflow at total pressure, implicit (flow.ts)
  var pL = vec2f(pb, 0.0); var pU = vec2f(pb, 0.0);
  if (hasL) { pL = p[cellL]; }
  if (hasU) { pU = p[cellU]; }
  src += ((pL.x - pU.x) + (pL.y - pU.y)) * Aa * Af;
  if (A == DRIVE) { src += drv[0] * Aa * Af * ext; } // streamwise-periodic body force (flow.ts drive)
  src += drv[4u + VA + f] * Aa * Af * ext; // explicit body force (flow.ts bodyForce, e.g. QCR)
  if (HAS_POR == 1u) { // porous sink (flow.ts)
    var pr = 0.0;
    if (hasL) { pr += wL * porR(cellL); }
    if (hasU) { pr += wU * porR(cellU); }
    ap += Aa * Af * pr;
  }
  for (var bi = 0u; bi < 2u; bi++) {
    let b = select(B2, B1, bi == 0u);
    let wOther = select(w1, w2, bi == 0u);
    let Nb = nAx(b);
    let tb = ijk[b];
    let area = ext * wOther;
    let sF = shiftB(bi, ijk, t, hasL, hasU, wL, wU, tb, Nb, Af);
    for (var side = 0u; side < 2u; side++) {
      let sg = select(1, -1, side == 0u);
      var q = ijk;
      q[b] = tb + side;
      var mflux = 0.0; var open = 0.0;
      if (hasL) { q[A] = tL; let vi = velBi(bi, q); let o = apv(vi); mflux += vel[vi] * o * wL * wOther; open += o * wL; }
      if (hasU) { q[A] = t; let vi = velBi(bi, q); let o = apv(vi); mflux += vel[vi] * o * wU * wOther; open += o * wU; }
      let Fo = RHO * mflux * f32(sg);
      let phi = select(1.0, open / ext, HAS_AP == 1u);
      let inDomain = perAx(b) || select(tb + 1u < Nb, tb > 0u, side == 0u);
      if (inDomain) {
        let nbF = nbA(f, b, sg);
        var tni = i32(tb) + sg;
        if (tni < 0) { tni += i32(Nb); } else if (tni >= i32(Nb)) { tni -= i32(Nb); }
        let tn = u32(tni);
        let dcen = select(ccen(b, tn) - ccen(b, tb), f32(sg) * 0.5 * (dl(b, tb) + dl(b, tn)), perAx(b));
        let dist0 = abs(dcen);
        var dist = dist0;
        if (HAS_AP == 1u) { dist = max(0.05 * dist0, abs(dcen + shiftB(bi, ijk, t, hasL, hasU, wL, wU, tn, Nb, apv(VA + nbF)) - sF)); }
        var r = ijk;
        r[b] = tn;
        var bothSolid = true;
        var muS = 0.0; var muN = 0.0;
        if (hasL) { r[A] = tL; let cn = cidx(r.x, r.y, r.z); if (fluid(cn)) { bothSolid = false; muS += mu(cn); muN += 1.0; } }
        if (hasU) { r[A] = t; let cn = cidx(r.x, r.y, r.z); if (fluid(cn)) { bothSolid = false; muS += mu(cn); muN += 1.0; } }
        if (HAS_AP == 1u && !bothSolid && phi < 1.0) {
          // Partly blocked CV face (flow.ts): the blocked part is a wall at A h / 2.
          ap += (1.0 - phi) * muFW * area / max(0.5 * Af * dl(b, tb), 0.02 * dl(b, tb));
        }
        if (bothSolid) {
          // Wall at the mean cut-cell distance of cells L and U (flow.ts); with apertures at A h / 2.
          let h = 0.5 * dl(b, tb) * select(1.0, max(Af, 0.04), HAS_AP == 1u);
          var ws = 0.0; var wn = 0.0;
          if (hasL) { ws += wdist(cellL, 2u * b + side, h); wn += 1.0; }
          if (hasU) { ws += wdist(cellU, 2u * b + side, h); wn += 1.0; }
          ap += muFW * area / max(0.01 * dist0, ws / wn);
          continue;
        }
        // CV-face (cell-edge) viscosity: mean over the fluid cells of both rows (flow.ts).
        if (hasL && fluid(cellL)) { muS += mu(cellL); muN += 1.0; }
        if (hasU && fluid(cellU)) { muS += mu(cellU); muN += 1.0; }
        let muE = select(muF, muS / muN, muN > 0.0);
        let Dv = phi * muE * area / dist;
        let cv = Dv + max(-Fo, 0.0);
        ap += cv;
        let unb = vel[VA + nbF];
        let unbC = uConv(nbF, b);
        if (flags[SA + nbF] == 1u) { src += select(cv * unb, Dv * unb + max(-Fo, 0.0) * unbC, CLOSED_CONV == 1u && HAS_AP == 1u); } else { nb[2u + 2u * bi + side] = cv; }
        let wgt = 0.5 * dl(b, tb) / dist0;
        src -= CENTRAL() * Fo * dcf(f, nbF, sg, b, Fo, (1.0 - wgt) * uf + wgt * unbC);
      } else {
        let s = 2u * b + side;
        let o0 = select(0u, 1u, b == 0u);
        let o1 = select(2u, 1u, b == 2u);
        let tc = min(select(t - 1u, t, hasU), NA - 1u);
        let rr = select(ijk[o0], tc, o0 == A);
        let qq = select(ijk[o1], tc, o1 == A);
        let m = rr + select(NX, NY, b == 0u) * qq;
        var symOff = 0u; var wvOff = 0u;
        switch (s) {
          ${[0, 1, 2, 3, 4, 5].map((s) => `case ${s}u: { symOff = ${SY[s]}u; wvOff = ${WV[s]}u; }`).join("\n          ")}
          default: {}
        }
        let code = flags[symOff + m];
        if (code == 0u || code == 2u) {
          let Dw = muFW * area / (0.5 * dl(b, tb));
          ap += Dw;
          if (code == 0u) { src += Dw * stat[wvOff + 3u * m + A]; }
        }
      }
    }
  }
  if (invDt() > 0.0) {
    // Implicit Euler rho V (u - u_old) / dt, V the staggered control volume; BDF2 (weight b2 = 1)
    // rho V (1.5 u - 2 u_old + 0.5 u_old2) / dt.
    let at = RHO * ext * Aa * Af * invDt();
    let b2 = stat[${BDF}u];
    ap += at * (1.0 + 0.5 * b2);
    src += at * ((1.0 + b2) * vold[VA + f] - 0.5 * b2 * vold2[VA + f]);
  }
  var sum = 0.0; var accn = 0.0;
  for (var m = 0u; m < 6u; m++) { let c = nb[m]; if (c != 0.0) { sum += c; accn += c * vel[VA + nbIndex(f, m)]; } }
  let res = src + accn - ap * uf;
  acc += vec4f(abs(res), abs(ap * uf), 0.0, 0.0);
  let apR = ap / ALPHA();
  coef[2u * f] = vec4f(apR, nb[0], nb[1], nb[2]);
  coef[2u * f + 1u] = vec4f(nb[3], nb[4], nb[5], src + (apR - ap) * uf);
  dco[VA + f] = Aa * Af / max(apR - sum, 1e-30);
}
let ts = treeSum(li, acc);
if (li == 0u) { part[SLOT * ${G}u + wid.x] = ts; }`,
      }),
    );

    // ---- red-black Gauss-Seidel on faces (colour by i + j + k).
    const sweepK = [0, 1, 2].map((a) =>
      [0, 1].map((color) =>
        defineKernel(device, {
          label: `simplec/sweep-${a}-${color}`,
          workgroupSize: WG,
          bindings: { coef: { storage: "array<vec4f>" }, vel: { storage: "array<f32>", access: "read_write" } },
          preamble: compConsts(a),
          body: /* wgsl */ `
if (index >= NF) { return; }
let i = index % D0; let j = (index / D0) % D1; let k = index / (D0 * D1);
if (((i + j + k) & 1u) != ${color}u) { return; }
let c0 = coef[2u * index];
if (c0.x == 0.0) { return; }
let c1 = coef[2u * index + 1u];
var s = c1.w;
if (c0.y != 0.0) { s += c0.y * vel[VA + nbA(index, A, -1)]; }
if (c0.z != 0.0) { s += c0.z * vel[VA + nbA(index, A, 1)]; }
if (c0.w != 0.0) { s += c0.w * vel[VA + nbA(index, B1, -1)]; }
if (c1.x != 0.0) { s += c1.x * vel[VA + nbA(index, B1, 1)]; }
if (c1.y != 0.0) { s += c1.y * vel[VA + nbA(index, B2, -1)]; }
if (c1.z != 0.0) { s += c1.z * vel[VA + nbA(index, B2, 1)]; }
vel[VA + index] = s / c0.x;`,
        }),
      ),
    );

    // ---- mass imbalance on the fluid box -> pressure right side (and |m| partial sums).
    const boxConsts = /* wgsl */ `
const I0 = ${i0}u; const J0 = ${j0}u; const K0 = ${k0}u; const BNX = ${BNX}u; const BNY = ${BNY}u; const BN = ${BN}u;
const V0 = ${velOff[0]}u; const V1 = ${velOff[1]}u; const V2 = ${velOff[2]}u;
const S0 = ${SO[0]}u; const S1 = ${SO[1]}u; const S2 = ${SO[2]}u;
fn fxI(i: u32, j: u32, k: u32) -> u32 { return i + (NX + 1u) * (j + NY * k); }
fn fyI(i: u32, j: u32, k: u32) -> u32 { return i + NX * (j + (NY + 1u) * k); }
fn fzI(i: u32, j: u32, k: u32) -> u32 { return i + NX * (j + NY * k); }
${perW}`;
    const GB = Math.max(1, Math.min(MAXG, Math.ceil(BN / WG)));
    const massK = defineKernel(device, {
      label: "simplec/mass",
      workgroupSize: WG,
      bindings: { stat: { storage: "array<f32>" }, flags: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, rhs: { storage: "array<f32>", access: "read_write" }, part: { storage: "array<vec4f>", access: "read_write" } },
      preamble: common + boxConsts + tree,
      body: /* wgsl */ `
var acc = vec4f(0.0);
for (var lc = gid.x; lc < BN; lc += ${GB}u * ${WG}u) {
  let i = lc % BNX + I0; let j = (lc / BNX) % BNY + J0; let k = lc / (BNX * BNY) + K0;
  var m = 0.0;
  if (fluid(cidx(i, j, k))) {
    let a1 = V0 + fxI(i + 1u, j, k); let a0 = V0 + fxI(i, j, k);
    let b1 = V1 + fyI(i, j + 1u, k); let b0 = V1 + fyI(i, j, k);
    let c1 = V2 + fzI(i, j, k + 1u); let c0 = V2 + fzI(i, j, k);
    m = RHO * (dl(1u, j) * dl(2u, k) * (apv(a1) * vel[a1] - apv(a0) * vel[a0])
      + dl(0u, i) * dl(2u, k) * (apv(b1) * vel[b1] - apv(b0) * vel[b0])
      + dl(0u, i) * dl(1u, j) * (apv(c1) * vel[c1] - apv(c0) * vel[c0]));
  }
  rhs[lc] = -m;
  acc += vec4f(abs(m), 0.0, 0.0, 0.0);
}
let ts = treeSum(li, acc);
if (li == 0u) { part[3u * ${G}u + wid.x] = ts; }`,
    });

    // ---- pressure-correction operator, fine level, in the stencil layout.
    const popK = defineKernel(device, {
      label: "simplec/pressure-operator",
      workgroupSize: WG,
      bindings: { stat: { storage: "array<f32>" }, flags: { storage: "array<u32>" }, dco: { storage: "array<f32>" }, ca: { storage: "array<vec4f>", access: "read_write" }, cb: { storage: "array<vec4f>", access: "read_write" } },
      preamble: common + boxConsts + `\nconst PIN = ${pin}u;`,
      body: /* wgsl */ `
if (index >= BN) { return; }
let i = index % BNX + I0; let j = (index / BNX) % BNY + J0; let k = index / (BNX * BNY) + K0;
if (!fluid(cidx(i, j, k))) { ca[index] = vec4f(0.0); cb[index] = vec4f(0.0, 0.0, 1.0, 0.0); return; }
var c = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
var diag = 0.0;
let Ax = dl(1u, j) * dl(2u, k); let Ay = dl(0u, i) * dl(2u, k); let Az = dl(0u, i) * dl(1u, j);
// The upper face of the last cell on a periodic axis is the wrap face, stored at index 0.
let xh = select(i + 1u, 0u, PX && i + 1u == NX); let yh = select(j + 1u, 0u, PY && j + 1u == NY); let zh = select(k + 1u, 0u, PZ && k + 1u == NZ);
var fI = array<u32, 6>(V0 + fxI(i, j, k), V0 + fxI(xh, j, k), V1 + fyI(i, j, k), V1 + fyI(i, yh, k), V2 + fzI(i, j, k), V2 + fzI(i, j, zh));
var sI = array<u32, 6>(S0 + fxI(i, j, k), S0 + fxI(xh, j, k), S1 + fyI(i, j, k), S1 + fyI(i, yh, k), S2 + fzI(i, j, k), S2 + fzI(i, j, zh));
var ar = array<f32, 3>(Ax, Ay, Az);
for (var m = 0u; m < 6u; m++) {
  let st = flags[sI[m]];
  if (st == 1u) { continue; }
  let gg = RHO * ar[m / 2u] * apv(fI[m]) * dco[fI[m]];
  diag += gg;
  if (st == 0u) { c[m] = gg; }
}
if (index == PIN) { diag += diag; }
ca[index] = vec4f(c[0], c[1], c[2], c[3]);
cb[index] = vec4f(c[4], c[5], diag, 0.0);`,
    });

    // ---- corrections.
    const corrK = [0, 1, 2].map((a) =>
      defineKernel(device, {
        label: `simplec/correct-${a}`,
        workgroupSize: WG,
        bindings: { flags: { storage: "array<u32>" }, dco: { storage: "array<f32>" }, pc: { storage: "array<f32>" }, vel: { storage: "array<f32>", access: "read_write" } },
        preamble: compConsts(a) + `\nconst I0 = ${i0}u; const J0 = ${j0}u; const K0 = ${k0}u; const BNX = ${BNX}u; const BNY = ${BNY}u;\nfn loc(q: vec3u) -> u32 { return (q.x - I0) + BNX * ((q.y - J0) + BNY * (q.z - K0)); }`,
        body: /* wgsl */ `
if (index >= NF) { return; }
if (flags[SA + index] == 1u) { return; }
var ijk = vec3u(index % D0, (index / D0) % D1, index / (D0 * D1));
let t = ijk[A];
var pL = 0.0; var pU = 0.0;
if (t > 0u) { var q = ijk; q[A] = t - 1u; pL = pc[loc(q)]; } else if (perAx(A)) { var q = ijk; q[A] = NA - 1u; pL = pc[loc(q)]; }
if (t < NA) { pU = pc[loc(ijk)]; }
vel[VA + index] += dco[VA + index] * (pL - pU);`,
      }),
    );
    const pupK = defineKernel(device, {
      label: "simplec/pressure-update",
      workgroupSize: WG,
      bindings: { stat: { storage: "array<f32>" }, flags: { storage: "array<u32>" }, pc: { storage: "array<f32>" }, p: { storage: "array<vec2f>", access: "read_write" } },
      preamble: common + boxConsts,
      body: /* wgsl */ `
if (index >= BN) { return; }
let i = index % BNX + I0; let j = (index / BNX) % BNY + J0; let k = index / (BNX * BNY) + K0;
let c = cidx(i, j, k);
if (!fluid(c)) { return; }
// Two-sum update of the hi + lo pair (an f32 add would drop increments below ulp(p)).
let q = p[c];
let d = ${f32s(o.alphaP)} * pc[index];
let s = q.x + d;
let bb = s - q.x;
let err = (q.x - (s - bb)) + (d - bb);
let lo = q.y + err;
let hi = s + lo;
p[c] = vec2f(hi, lo - (hi - s));`,
    });

    // ---- periodic: face n := face 0 along each periodic axis (velocity component of that axis).
    const syncK = [0, 1, 2].map((a) =>
      per[a]
        ? defineKernel(device, {
          label: `simplec/periodic-sync-${a}`,
          workgroupSize: WG,
          bindings: { vel: { storage: "array<f32>", access: "read_write" } },
          preamble: compConsts(a),
          body: /* wgsl */ `
if (index >= NF) { return; }
if (coordA(index, A) != 0u) { return; }
vel[VA + index + NA * strideA(A)] = vel[VA + index];`,
        })
        : null,
    );
    // ---- streamwise-periodic drive (flow.ts adjustDrive): one workgroup sums the periodic plane's mass
    // flow and its response to gradP, then every active face of the drive component moves by d ext dgradP.
    const driveSumK = dr
      ? defineKernel(device, {
        label: "simplec/drive-sum",
        workgroupSize: WG,
        bindings: { stat: { storage: "array<f32>" }, flags: { storage: "array<u32>" }, vel: { storage: "array<f32>" }, dco: { storage: "array<f32>" }, drv: { storage: "array<f32>", access: "read_write" } },
        preamble: common + compConsts(dr.axis) + tree + `\nconst TARGET = ${f32s(dr.massFlow)};`,
        body: /* wgsl */ `
let n1 = fdimA(B1); let n2 = fdimA(B2);
let ext = 0.5 * (dl(A, 0u) + dl(A, NA - 1u));
var acc = vec4f(0.0);
for (var m = li; m < n1 * n2; m += ${WG}u) {
  let u1 = m % n1; let u2 = m / n1;
  let f = u1 * strideA(B1) + u2 * strideA(B2);
  if (flags[SA + f] != 0u) { continue; }
  let ar = RHO * dl(B1, u1) * dl(B2, u2) * apv(VA + f);
  acc += vec4f(ar * vel[VA + f], ar * dco[VA + f] * ext, 0.0, 0.0);
}
let ts = treeSum(li, acc);
if (li == 0u) {
  var db = 0.0;
  if (ts.y > 0.0) { db = (TARGET - ts.x) / ts.y; }
  drv[0] = drv[0] + db;
  drv[1] = db;
}`,
      })
      : null;
    const driveApplyK = dr
      ? defineKernel(device, {
        label: "simplec/drive-apply",
        workgroupSize: WG,
        bindings: { stat: { storage: "array<f32>" }, flags: { storage: "array<u32>" }, dco: { storage: "array<f32>" }, drv: { storage: "array<f32>" }, vel: { storage: "array<f32>", access: "read_write" } },
        preamble: common + compConsts(dr.axis),
        body: /* wgsl */ `
if (index >= NF) { return; }
if (flags[SA + index] != 0u) { return; }
let t = coordA(index, A);
let ext = 0.5 * (dl(A, select(t - 1u, NA - 1u, t == 0u)) + dl(A, t));
vel[VA + index] += dco[VA + index] * ext * drv[1];`,
      })
      : null;

    // ---- bind.
    const st = this.stencil;
    const asm = assembleK.map((k, a) => k.bind({ stat: this.stat, flags, vel: this.vel, vold: this.vold, vold2: this.vold2, drv: this.drv, p: this.p, coef, dco: this.dco, part: this.part }, `assemble ${a}`));
    const sync = syncK.map((k, a) => k?.bind({ vel: this.vel }, `periodic sync ${a}`) ?? null);
    const dSum = driveSumK?.bind({ stat: this.stat, flags, vel: this.vel, dco: this.dco, drv: this.drv }, "drive sum");
    const dApply = driveApplyK?.bind({ stat: this.stat, flags, dco: this.dco, drv: this.drv, vel: this.vel }, "drive apply");
    const swp = sweepK.map((ks, a) => ks.map((k, c) => k.bind({ coef, vel: this.vel }, `sweep ${a} ${c}`)));
    const mass = massK.bind({ stat: this.stat, flags, vel: this.vel, rhs: st.r, part: this.part }, "mass");
    const pop = popK.bind({ stat: this.stat, flags, dco: this.dco, ca: st.coef[0]!.a, cb: st.coef[0]!.b }, "pressure operator");
    const corr = corrK.map((k, a) => k.bind({ flags, dco: this.dco, pc: st.x, vel: this.vel }, `correct ${a}`));
    const pup = pupK.bind({ stat: this.stat, flags, pc: st.x, p: this.p }, "pressure update");
    this.encodeAssemble = (enc, a) => {
      const pass = enc.beginComputePass();
      asm[a]!.run(pass, this.groups[a]!);
      pass.end();
    };
    this.encodeOuter = (enc) => {
      let pass = enc.beginComputePass();
      for (let a = 0; a < 3; a++) {
        asm[a]!.run(pass, this.groups[a]!);
        for (let s = 0; s < o.momentumSweeps; s++) for (const c of [0, 1]) swp[a]![c]!.runLinear(pass, nfs[a]!);
        sync[a]?.runLinear(pass, nfs[a]!);
      }
      mass.run(pass, GB);
      pop.runLinear(pass, BN);
      pass.end();
      st.encodeCg(enc, o.pIters, o.pTol);
      pass = enc.beginComputePass();
      for (let a = 0; a < 3; a++) corr[a]!.runLinear(pass, nfs[a]!);
      pup.runLinear(pass, BN);
      if (dSum && dApply && dr) { dSum.run(pass, 1); dApply.runLinear(pass, nfs[dr.axis]!); }
      for (let a = 0; a < 3; a++) sync[a]?.runLinear(pass, nfs[a]!);
      pass.end();
    };
  }

  /** Time-accurate stepping: the CPU solver's (steady) d = A / (a_P - sum a_nb) gains the rho V / dt
   *  diagonal, 1/d' = 1/d + rho ext / dt (ext the control-volume length along the component), so the
   *  coarse pressure levels match the GPU's fine operator (with slip walls the steady d is unbounded). */
  private dtD(): void {
    if (!(this.o.dt > 0)) return;
    const cpu = this.cpu, g = cpu.g, D = [g.dx, g.dy, g.dz], rho = cpu.prob.rho;
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = cpu.fd[a]!, dl = D[a]!, N = dl.length, d = cpu.dcoef[a]!;
      for (let kk = 0; kk < d2; kk++) for (let j = 0; j < d1; j++) for (let i = 0; i < d0; i++) {
        const t = a === 0 ? i : a === 1 ? j : kk, f = i + d0 * (j + d1 * kk);
        const ext = 0.5 * ((t > 0 ? dl[t - 1]! : cpu.per[a] ? dl[N - 1]! : 0) + (t < N ? dl[t]! : 0));
        const inv = 1 / d[f]! + ((this.o.timeScheme === "bdf2" ? 1.5 : 1) * rho * ext) / this.o.dt;
        d[f] = d[f]! > 0 || d[f] === Infinity ? 1 / inv : d[f]!;
      }
    }
  }

  /** CPU pressure-correction hierarchy from the CPU solver's current d coefficients (coarsening
   *  decisions recorded on the first build and reused, so refreshed levels keep their sizes). */
  private buildLevels(): Level[] {
    const cpu = this.cpu;
    const op = cpu.pressureOperator(new Float64Array(cpu.pGrid.n));
    const log = this.axesLog;
    const first = log.length === 0;
    const semi0 = strengthSemi(0.25);
    const mg = buildMg(op, {
      coarse: "series",
      semi: (L, depth) => {
        if (first) log[depth] = semi0(L);
        return log[depth]!;
      },
    });
    return mg.levels;
  }

  /**
   * One time step (needs `dt` > 0; implicit Euler or BDF2, `timeScheme`): the current velocities become the old level, then
   * outer iterations converge the step to `tol` (combined momentum residual) or `maxOuter`. No f64
   * projection; `download()` reads the state.
   */
  async step(opts: { tol?: number; maxOuter?: number } = {}): Promise<GpuFlowResult> {
    if (!(this.o.dt > 0)) throw new Error("GpuSimplec.step: construct with dt > 0");
    const enc = this.device.createCommandEncoder();
    const bdf2 = this.o.timeScheme === "bdf2" && this.steps > 0;
    if (bdf2) enc.copyBufferToBuffer(this.vold, 0, this.vold2, 0, this.nv * 4);
    enc.copyBufferToBuffer(this.vel, 0, this.vold, 0, this.nv * 4);
    this.device.queue.submit([enc.finish()]);
    this.device.queue.writeBuffer(this.stat, this.bdfOff * 4, Float32Array.of(bdf2 ? 1 : 0));
    this.steps++;
    return this.solve({ tol: opts.tol ?? 1e-5, maxOuter: opts.maxOuter ?? 30, stall: 1e9, project: false });
  }

  /** Changes the time step (0 = steady). The coarse pressure levels are rebuilt from the new
   *  operator after the next batch of outer iterations. */
  setDt(dt: number): void {
    this.o.dt = dt;
    this.steps = 0; // a new step size restarts the BDF2 history (first step Euler)
    this.device.queue.writeBuffer(this.stat, this.idtOff * 4, Float32Array.of(dt > 0 ? 1 / dt : 0));
    this.device.queue.writeBuffer(this.stat, this.bdfOff * 4, Float32Array.of(0));
    this.coarseStale = true;
  }

  /**
   * Pseudo-transient continuation to a steady state: implicit-Euler steps of `dt` (each converged to
   * `stepTol`) until the largest velocity change over a step, relative to the largest velocity, is
   * below `change`; then the steady solve (dt = 0) finishes from there. For flows where steady SIMPLEC
   * stalls (jets into headers above port Re ~1000) but a steady state exists.
   */
  async settle(opts: { dt: number; change?: number; maxSteps?: number; stepTol?: number; stepOuter?: number; tol?: number; maxOuter?: number; log?: (s: string) => void }): Promise<GpuFlowResult & { steps: number }> {
    const prev = this.o.dt;
    this.setDt(opts.dt);
    const change = opts.change ?? 1e-5, maxSteps = opts.maxSteps ?? 2000, every = 10;
    let steps = 0, last: Float32Array | null = null, rel = Infinity;
    const nv = this.nv;
    while (steps < maxSteps) {
      for (let s = 0; s < every && steps < maxSteps; s++, steps++) await this.step({ tol: opts.stepTol ?? 1e-5, maxOuter: opts.stepOuter ?? 30 });
      const [v] = (await readBuffers(this.device, [{ buffer: this.vel, byteLength: nv * 4 }])) as [Float32Array];
      if (last) {
        let dmax = 0, vmax = 0;
        for (let f = 0; f < nv; f++) { dmax = Math.max(dmax, Math.abs(v[f]! - last[f]!)); vmax = Math.max(vmax, Math.abs(v[f]!)); }
        rel = dmax / Math.max(vmax, 1e-30) / every;
        if (opts.log && steps % 100 === 0) opts.log(`settle step ${steps}: max change per step ${rel.toExponential(2)}`);
        if (rel < change) break;
      }
      last = v;
    }
    this.setDt(prev);
    const r = await this.solve({ tol: opts.tol, maxOuter: opts.maxOuter, log: opts.log });
    opts.log?.(`settle: ${steps} steps of ${opts.dt} s (last change ${rel.toExponential(2)}), steady finish ${r.outer} outer, converged ${r.converged}`);
    return { ...r, steps };
  }

  /** GPU buffers other kernels may share (the k-omega update, gpuSst.ts): face velocities (components
   *  at `velOff`) and the f32 static block whose per-cell viscosity (at `muOff`) and wall-shear
   *  viscosity (at `muwOff`, -1 = use mu) the momentum assembly reads. */
  get shared(): { vel: GPUBuffer; stat: GPUBuffer; velOff: readonly number[]; nv: number; muOff: number; muwOff: number; drv: GPUBuffer } {
    return { vel: this.vel, stat: this.stat, velOff: this.velOff, nv: this.nv, muOff: this.muOff, muwOff: this.muwOff, drv: this.drv };
  }

  /** Momentum under-relaxation (and optionally the deferred-correction weight) from the next outer
   *  iteration on; the coarse pressure levels follow after the next batch. */
  setRelax(alphaU: number, central = this.o.central): void {
    this.o.alphaU = alphaU;
    this.o.central = central;
    this.device.queue.writeBuffer(this.stat, this.rlxOff * 4, Float32Array.of(alphaU, central));
    this.coarseStale = true;
  }

  /** Saves (restore false) or restores the velocities, pressure and drive of `saved`. */
  private copyState(restore: boolean): void {
    const enc = this.device.createCommandEncoder();
    const live = [this.vel, this.p, this.drv], sizes = [this.nv * 4, this.cpu.g.n * 8, 16];
    live.forEach((b, i) => (restore ? enc.copyBufferToBuffer(this.saved[i]!, 0, b, 0, sizes[i]!) : enc.copyBufferToBuffer(b, 0, this.saved[i]!, 0, sizes[i]!)));
    this.device.queue.submit([enc.finish()]);
  }

  /** Current momentum under-relaxation (a steady solve's backoff lowers it). */
  get alphaU(): number {
    return this.o.alphaU;
  }

  /** Restarts from the CPU solver's velocities, pressure and d coefficients at momentum relaxation
   *  `alphaU`: a driver's backoff when the divergence began before the solve's own restart point
   *  (the RANS spin-up in cht.ts calls solve() in short chunks between SST updates). */
  restart(alphaU: number): void {
    this.upload();
    this.setRelax(alphaU);
    const levels = this.buildLevels();
    for (let l = 1; l < levels.length; l++) this.stencil.updateLevel(l, levels[l]!);
  }

  /** Copies the CPU solver's velocities and pressure to the GPU. */
  upload(): void {
    const q = this.device.queue;
    for (let a = 0; a < 3; a++) q.writeBuffer(this.vel, this.velOff[a]! * 4, Float32Array.from(this.cpu.vel[a]!));
    const pp = new Float32Array(2 * this.cpu.p.length);
    this.cpu.p.forEach((v, c) => { const hi = Math.fround(v); pp[2 * c] = hi; pp[2 * c + 1] = Math.fround(v - hi); });
    q.writeBuffer(this.p, 0, pp);
    q.writeBuffer(this.drv, 0, Float32Array.of(this.cpu.gradP, 0, 0, 0));
    const bf = this.cpu.bodyForce;
    if (bf) for (let a = 0; a < 3; a++) q.writeBuffer(this.drv, 16 + this.velOff[a]! * 4, Float32Array.from(bf[a]!));
  }

  /** New per-cell viscosity (CHT coupling, eddy viscosity): the CPU solver's `mu` is updated too,
   *  and the wall-shear viscosity is re-uploaded from the CPU solver's `muWall`. */
  setMu(mu: Float64Array): void {
    this.cpu.mu.set(mu);
    this.device.queue.writeBuffer(this.stat, this.muOff * 4, Float32Array.from(mu));
    this.device.queue.writeBuffer(this.stat, this.muwOff * 4, Float32Array.from(this.cpu.muWall, (v) => (Number.isNaN(v) ? -1 : v)));
  }

  /** Reads the GPU state into the CPU solver (velocities, pressure, d coefficients). */
  async download(): Promise<void> {
    const nv = this.velOff[2]! + this.nfs[2]!;
    const [v, p, d, dv] = (await readBuffers(this.device, [
      { buffer: this.vel, byteLength: nv * 4 },
      { buffer: this.p, byteLength: this.cpu.g.n * 8 },
      { buffer: this.dco, byteLength: nv * 4 },
      { buffer: this.drv, byteLength: 16 },
    ])) as [Float32Array, Float32Array, Float32Array, Float32Array];
    if (this.cpu.prob.drive) this.cpu.gradP = dv[0]!;
    for (let a = 0; a < 3; a++) {
      const o = this.velOff[a]!, m = this.nfs[a]!;
      for (let f = 0; f < m; f++) {
        this.cpu.vel[a]![f] = v[o + f]!;
        this.cpu.dcoef[a]![f] = d[o + f]!;
      }
    }
    for (let c = 0; c < this.cpu.p.length; c++) this.cpu.p[c] = p[2 * c]! + p[2 * c + 1]!;
  }

  private async refreshCoarse(): Promise<void> {
    const nv = this.velOff[2]! + this.nfs[2]!;
    const [d] = (await readBuffers(this.device, [{ buffer: this.dco, byteLength: nv * 4 }])) as [Float32Array];
    for (let a = 0; a < 3; a++) {
      const o = this.velOff[a]!, m = this.nfs[a]!;
      for (let f = 0; f < m; f++) this.cpu.dcoef[a]![f] = d[o + f]!;
    }
    const levels = this.buildLevels();
    for (let l = 1; l < levels.length; l++) this.stencil.updateLevel(l, levels[l]!);
  }

  /**
   * Runs GPU outer iterations, then (unless `project: false`) copies the state to the CPU solver and
   * makes one f64 projection. Convergence: the momentum residual over all three components together
   * (sum |r| / sum |a_P u|) below `tol`. In f32 it floors: velocity round-off (1e-7 relative) leaves
   * pressure-correction noise of ~1e-2 Pa near 1e5 Pa, which dominates the per-component residual of
   * the small transverse velocities (the CPU's criterion) -- so the run also stops, `floor: true`, when
   * the combined residual has not improved by 10% over `stall` outer iterations.
   */
  async solve(opts: { tol?: number; maxOuter?: number; stall?: number; project?: boolean; log?: (s: string) => void } = {}): Promise<GpuFlowResult> {
    const tol = opts.tol ?? 1e-6, maxOuter = opts.maxOuter ?? 4000, stall = opts.stall ?? 300;
    const G = Math.max(...this.groups);
    const history: [number, number][] = [];
    let outer = 0, converged = false, floor = false, sinceRefresh = 0, best = Infinity, bestAt = 0;
    // Steady solves back off on divergence: restore the starting state, relax momentum harder (x0.7,
    // down to 0.2) and start again. Unlimited linear upwind can blow up in the start-up transient of
    // jets into plenums (Qu & Mudawar Re 1454: NaN by outer 80 at alphaU 0.8; converged at 0.6).
    const backoff = !(this.o.dt > 0);
    if (backoff) this.copyState(false);
    // The d coefficients of the coarse pressure levels at the start (refreshed ones may be blown up).
    const d0 = backoff ? this.cpu.dcoef.map((d) => Float64Array.from(d)) : null;
    while (outer < maxOuter) {
      const enc = this.device.createCommandEncoder();
      const nb = Math.min(this.o.batch, maxOuter - outer);
      for (let b = 0; b < nb; b++) this.encodeOuter(enc);
      this.device.queue.submit([enc.finish()]);
      outer += nb;
      sinceRefresh += nb;
      const [part] = (await readBuffers(this.device, [{ buffer: this.part, byteLength: 4 * G * 16 }])) as [Float32Array];
      // Residuals of the last outer iteration in the batch (momentum before its sweeps, mass after them).
      let r = 0, sc = 0;
      for (let a = 0; a < 3; a++)
        for (let w = 0; w < this.groups[a]!; w++) { r += part[4 * (a * G + w)]!; sc += part[4 * (a * G + w) + 1]!; }
      const rm = sc > 0 ? r / sc : r;
      let mass = 0;
      for (let w = 0; w < G; w++) mass += part[4 * (3 * G + w)]!;
      const rmass = mass / this.mScale;
      history.push([rmass, rm]);
      if (opts.log && outer % 100 < nb) opts.log(`gpu outer ${outer}: mass ${rmass.toExponential(2)} momentum ${rm.toExponential(2)}`);
      if (!Number.isFinite(rmass) || !Number.isFinite(rm)) {
        if (!backoff || this.o.alphaU <= 0.2) break;
        const a = Math.max(0.2, 0.7 * this.o.alphaU);
        opts.log?.(`gpu outer ${outer}: diverged at alphaU ${this.o.alphaU.toFixed(2)}; restarting at ${a.toFixed(2)}`);
        this.copyState(true);
        this.setRelax(a);
        best = Infinity; bestAt = outer;
        d0!.forEach((d, i) => this.cpu.dcoef[i]!.set(d));
        const levels = this.buildLevels();
        for (let l = 1; l < levels.length; l++) this.stencil.updateLevel(l, levels[l]!);
        sinceRefresh = 0; // coarseStale (setRelax): refreshed from the new d after the next batch
        continue;
      }
      if (rm < tol) { converged = true; break; }
      if (rm < 0.9 * best) { best = rm; bestAt = outer; }
      else if (outer - bestAt >= stall) { floor = true; break; }
      if (sinceRefresh >= this.o.refreshEvery || this.coarseStale) { await this.refreshCoarse(); sinceRefresh = 0; this.coarseStale = false; }
    }
    const res: GpuFlowResult = { outer, converged, floor, history };
    const last = history[history.length - 1];
    // A diverged (NaN) field: no f64 projection (its pressure solve cannot converge on it and the
    // geometric-MG fallback would factor a coarse level of the whole problem).
    if (last && !(Number.isFinite(last[0]) && Number.isFinite(last[1]))) return res;
    if (opts.project !== false) {
      await this.download();
      res.projection = this.cpu.project({ alphaU: this.o.alphaU, central: this.o.central, scheme: this.o.scheme });
      this.upload();
    }
    return res;
  }
}
