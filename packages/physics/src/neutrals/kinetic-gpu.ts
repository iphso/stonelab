/** Kinetic atoms on the GPU: kinetic.ts's algorithm in WGSL, one thread per history, the same per-history PCG stream
 * (KineticRng), so a GPU history starts as its CPU twin and the two agree statistically (test/neutrals/gpu).
 *
 * What differs from the CPU reference, and why:
 *  - Exact particle ledger in integers. A history's weight is a 64-bit integer, W0 = 2^40 units at birth; every piece it
 *    loses (absorbed in a cell, pumped at a wall, killed by roulette, truncated) is subtracted as an integer, and the
 *    tallies are 64-bit integer atomics (two u32 words with carry). So source = absorbed + pumped + killed - gained +
 *    truncated holds exactly, per history and summed, whatever order the GPU adds in. Ionisation is then nu_iz / nu_abs
 *    times a cell's absorbed weight on the host (in f64), so iz = nu_iz n exactly, as on the CPU: the tubes' ion source
 *    is the Monte Carlo's, and the coupled particle ledger closes as tightly as the fluid one.
 *  - Every other tally (CX, energies, momentum, tracks in cells with no absorption) is fixed point, 2^32 per (birth
 *    weight x O(1) quantity), also integer atomics: order-independent, so a run is bit-reproducible and a coupled
 *    iteration with a fixed seed is a deterministic map, as on the CPU.
 *  - Flights are tracked in the frame of the atom's own toroidal angle (y = 0 at the start of each flight): f32 holds
 *    (R, Z, v_R, v_phi, v_Z) well, where Cartesian x, y would lose digits after many turns. The position is clamped to
 *    the cell it is known to be in (the cell index is exact), so f32 rounding cannot lose an atom between cells.
 *  - Batches for the statistical error are the dispatches (contiguous blocks of histories), not h mod B.
 */
import { createStorageBuffer, defineKernel, readBuffers, uniformStruct } from "webgpu-compute-kit";
import { E_CHARGE } from "../plasma/formulary";
import { type NeutralGrid2D } from "./diffusion2d";
import { type KineticInput, type KineticSolution } from "./kinetic";

export const KINETIC_WORKGROUP = 64;
const W0 = 2 ** 40; // integer weight units per history at birth
const FX = 2 ** 32; // fixed-point units per (birth weight x quantity)
// Per-cell tally slots (two u32 words each).
const S_ABS = 0, S_TRK = 1, S_ETRK = 2, S_VTRK = 3, S_CX = 4, S_EION = 5, S_MION = 6, S_WALL = 7, S_RET = 8, NSL = 9;
// Global slots after the cells.
const G_ABS = 0, G_PUMP = 1, G_KILL = 2, G_GAIN = 3, G_TRUNC = 4, G_EBORN = 5, G_EWOUT = 6, G_EION = 7, G_EWIN = 8, G_ELOSS = 9, G_EROUL = 10, G_ETRUNC = 11, G_SEGS = 12, NG = 13;
// Per-cell input stride: nuIz, nuCx, nuAbs, Ti, upar, bR, bZ, bPhi, Ts, face code x4, return fraction x4.
const CD = 17;
const OPEN = -1, MIRROR = -2;

const PARAMS = uniformStruct([
  ["nR", "u32"], ["nZ", "u32"], ["nSrc", "u32"], ["seed", "u32"],
  ["histOffset", "u32"], ["nHist", "u32"], ["maxSeg", "u32"], ["wallKind", "u32"],
  ["R0", "f32"], ["Z0", "f32"], ["dR", "f32"], ["dZ", "f32"],
  ["eOverM2", "f32"], ["vref", "f32"], ["tau0", "f32"], ["W0", "f32"],
  ["rLowU", "f32"], ["rSurvU", "f32"], ["cutU", "f32"], ["wallVt", "f32"],
] as const);

const SPEC = {
  label: "neutrals/kinetic",
  workgroupSize: KINETIC_WORKGROUP,
  bindings: {
    P: { uniform: PARAMS, structName: "KineticParams" },
    cd: { storage: "array<f32>" },
    src: { storage: "array<u32>" },
    T: { storage: "array<atomic<u32>>", access: "read_write" },
  },
  preamble: /* wgsl */ `
const PI: f32 = 3.14159265358979;
const NSL: u32 = ${NSL}u;
const NG: u32 = ${NG}u;
const CD: u32 = ${CD}u;
const TWO32: f32 = 4294967296.0;
var<workgroup> W: array<atomic<u32>, ${2 * NG}>;

fn pcgOut(state: u32) -> u32 {
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn pcgHash(x: u32) -> u32 { return pcgOut(x * 747796405u + 2891336453u); }
fn rnd(s: ptr<function, u32>) -> f32 {
  *s = *s * 747796405u + 2891336453u;
  return (f32(pcgOut(*s) >> 8u) + 0.5) / 16777216.0;
}
// KineticRng.normal: Box-Muller, the first draw under the log
fn normal(s: ptr<function, u32>) -> f32 {
  let a = rnd(s);
  let b = rnd(s);
  return sqrt(-2.0 * log(a)) * cos(2.0 * PI * b);
}

// ---- 64-bit integers as vec2<u32> (lo, hi), two's complement
fn u64f(x: f32) -> vec2<u32> { // x >= 0, rounded to an integer
  let r = round(x);
  let h = floor(r * (1.0 / TWO32));
  return vec2<u32>(u32(r - h * TWO32), u32(h));
}
fn neg64(v: vec2<u32>) -> vec2<u32> {
  let l = ~v.x + 1u;
  return vec2<u32>(l, ~v.y + select(0u, 1u, l == 0u));
}
fn i64f(x: f32) -> vec2<u32> { if (x < 0.0) { return neg64(u64f(-x)); } return u64f(x); }
fn fx(x: f32) -> vec2<u32> { return i64f(x * TWO32); } // fixed point: 2^32 per unit
fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn lt64(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }
fn nz64(a: vec2<u32>) -> bool { return a.x != 0u || a.y != 0u; }
fn f64of(v: vec2<u32>) -> f32 { return f32(v.y) * TWO32 + f32(v.x); }
// atomic 64-bit adds: the carry out of the low word goes into the high word, so the sum is exact and order-free
fn tadd(k: u32, v: vec2<u32>) {
  if (!nz64(v)) { return; }
  let o = atomicAdd(&T[2u * k], v.x);
  let h = v.y + select(0u, 1u, o + v.x < o);
  if (h != 0u) { atomicAdd(&T[2u * k + 1u], h); }
}
fn wadd(k: u32, v: vec2<u32>) {
  if (!nz64(v)) { return; }
  let o = atomicAdd(&W[2u * k], v.x);
  let h = v.y + select(0u, 1u, o + v.x < o);
  if (h != 0u) { atomicAdd(&W[2u * k + 1u], h); }
}
fn cdv(c: u32, k: u32) -> f32 { return cd[c * CD + k]; }
// 1 - exp(-x), accurate for small x (f32 has no expm1)
fn oneMinusExp(x: f32) -> f32 {
  if (x < 0.1) { return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x * (1.0 / 120.0))))); }
  return 1.0 - exp(-x);
}
`,
  body: /* wgsl */ `
if (index < P.nHist) {
  var s = pcgHash(pcgHash(P.seed) ^ (P.histOffset + index));
  let nC = P.nR * P.nZ;
  let gBase = nC * NSL;
  // ---- birth cell by bisection on the normalised source CDF, then a point uniform in its toroidal volume
  let u0 = rnd(&s);
  var lo = 0u;
  var hi = P.nSrc - 1u;
  loop {
    if (lo >= hi) { break; }
    let m = (lo + hi) >> 1u;
    if (bitcast<f32>(src[m]) < u0) { lo = m + 1u; } else { hi = m; }
  }
  var c = src[P.nSrc + lo];
  var i = c / P.nZ;
  var j = c - i * P.nZ;
  let Rm0 = P.R0 + f32(i) * P.dR;
  let Rp0 = Rm0 + P.dR;
  var R = sqrt(Rm0 * Rm0 + rnd(&s) * (Rp0 * Rp0 - Rm0 * Rm0));
  var z = P.Z0 + (f32(j) + rnd(&s)) * P.dZ;
  let vs = sqrt(cdv(c, 8u)) * P.vref;
  var vR = vs * normal(&s);
  var vP = vs * normal(&s);
  var vz = vs * normal(&s);
  var w = vec2<u32>(0u, ${W0 / 2 ** 32}u);
  let rSurvW = u64f(P.rSurvU);
  // The energy is the history's own (rotating the velocity into each flight's frame changes |v| by f32 rounding;
  // the components only give the direction), so the energy ledger closes to the fixed-point quantum.
  var E = (vR * vR + vP * vP + vz * vz) * P.eOverM2; // eV
  wadd(${G_EBORN}u, fx(E));
  var seg = 0u;
  loop {
    if (!nz64(w)) { break; }
    if (seg >= P.maxSeg) {
      wadd(${G_TRUNC}u, w); wadd(${G_ETRUNC}u, fx(f64of(w) / P.W0 * E));
      break;
    }
    seg++;
    let v = sqrt(E / P.eOverM2);
    let vc = sqrt(vR * vR + vP * vP + vz * vz);
    let uR = vR / vc;
    let uP = vP / vc;
    let uz = vz / vc;
    let cm = P.R0 + f32(i) * P.dR;
    let cp = cm + P.dR;
    let zm = P.Z0 + f32(j) * P.dZ;
    let zp = zm + P.dZ;
    R = clamp(R, cm, cp);
    z = clamp(z, zm, zp);
    // ---- distance to the faces ahead: planes Z = zm, zp; cylinders R = cm, cp in the flight's own frame (y = 0)
    var t = 3.0e38;
    var face = 4u;
    if (uz > 0.0) { t = (zp - z) / uz; face = 3u; } else if (uz < 0.0) { t = (zm - z) / uz; face = 2u; }
    let a = uR * uR + uP * uP;
    if (a > 1.0e-12) {
      let bq = 2.0 * R * uR;
      let co = (R - cp) * (R + cp); // <= 0: inside the outer cylinder
      if (co >= 0.0 && bq >= 0.0) { t = 0.0; face = 1u; }
      else {
        let sq = sqrt(max(bq * bq - 4.0 * a * co, 0.0));
        let r1 = select((sq - bq) / (2.0 * a), (-2.0 * co) / (bq + sq), bq > 0.0);
        if (r1 < t) { t = r1; face = 1u; }
      }
      if (cm > 0.0 && bq < 0.0) {
        let ci = (R - cm) * (R + cm);
        let dI = bq * bq - 4.0 * a * ci;
        if (dI >= 0.0) {
          let q = -0.5 * (bq - sqrt(dI));
          let r0 = ci / q;
          if (r0 < t) { t = r0; face = 0u; }
        }
      }
    }
    t = max(t, 0.0);
    // ---- analog CX, continuous absorption
    let nuIz = cdv(c, 0u);
    let nuCx = cdv(c, 1u);
    let nuA = cdv(c, 2u);
    var sCx = 3.0e38;
    if (nuCx > 0.0) { sCx = -log(rnd(&s)) * v / nuCx; }
    let collide = sCx < t;
    let sl = select(t, sCx, collide);
    let tau = sl / v;
    let bR = cdv(c, 5u);
    let bZ = cdv(c, 6u);
    let bP = cdv(c, 7u);
    // velocity along b at the flight's midpoint (e_R, e_phi turn along it)
    let xm = R + 0.5 * uR * sl;
    let ym = 0.5 * uP * sl;
    let Rmid = sqrt(xm * xm + ym * ym);
    let vp = (((vR * xm + vP * ym) / Rmid) * bR + vz * bZ + ((vP * xm - vR * ym) / Rmid) * bP) / P.vref;
    let base = c * NSL;
    if (nuA > 0.0) {
      let wf = f64of(w);
      var ab = u64f(wf * oneMinusExp(nuA * tau));
      if (lt64(w, ab)) { ab = w; }
      if (nz64(ab)) {
        tadd(base + ${S_ABS}u, ab); wadd(${G_ABS}u, ab);
        let ar = f64of(ab) / P.W0;
        let fiz = nuIz / nuA;
        tadd(base + ${S_ETRK}u, fx(ar * E)); tadd(base + ${S_VTRK}u, fx(ar * vp));
        let eIz = fx(ar * fiz * E);
        tadd(base + ${S_EION}u, eIz); wadd(${G_EION}u, eIz);
        tadd(base + ${S_MION}u, fx(ar * fiz * vp));
        wadd(${G_ELOSS}u, fx(ar * (1.0 - fiz) * E));
        w = sub64(w, ab);
      }
    } else {
      let tr = f64of(w) / P.W0 * tau / P.tau0;
      tadd(base + ${S_TRK}u, fx(tr)); tadd(base + ${S_ETRK}u, fx(tr * E)); tadd(base + ${S_VTRK}u, fx(tr * vp));
    }
    // ---- move, and turn the velocity into the new frame
    let x1 = R + uR * sl;
    let y1 = uP * sl;
    let R1 = sqrt(x1 * x1 + y1 * y1);
    let cs = x1 / R1;
    let sn = y1 / R1;
    let nvR = vR * cs + vP * sn;
    vP = vP * cs - vR * sn;
    vR = nvR;
    z += uz * sl;
    R = clamp(R1, cm, cp);
    z = clamp(z, zm, zp);
    if (collide) {
      // CX: the atom becomes an ion of the local drifting Maxwellian
      let wr = f64of(w) / P.W0;
      tadd(base + ${S_CX}u, fx(wr));
      let vt = sqrt(cdv(c, 3u)) * P.vref;
      let up = cdv(c, 4u);
      let nR = vt * normal(&s) + up * bR;
      let nP = vt * normal(&s) + up * bP;
      let nVz = vt * normal(&s) + up * bZ;
      let dv = (vR * bR + vz * bZ + vP * bP) - (nR * bR + nVz * bZ + nP * bP);
      tadd(base + ${S_MION}u, fx(wr * dv / P.vref));
      let En = (nR * nR + nP * nP + nVz * nVz) * P.eOverM2;
      let dE = fx(wr * (E - En));
      tadd(base + ${S_EION}u, dE); wadd(${G_EION}u, dE);
      vR = nR; vP = nP; vz = nVz; E = En;
    } else if (face < 4u) {
      let code = cdv(c, 9u + face);
      if (code == ${MIRROR}.0) { vz = -vz; z = zp; }
      else if (code == ${OPEN}.0) {
        if (face == 0u) { i -= 1u; R = cm; } else if (face == 1u) { i += 1u; R = cp; }
        else if (face == 2u) { j -= 1u; z = zm; } else { j += 1u; z = zp; }
        c = i * P.nZ + j;
      } else {
        // wall: (1 - albedo) of the weight is pumped, the rest re-emitted diffusely
        let wf = f64of(w);
        var lost = u64f(wf * (1.0 - code));
        if (lt64(w, lost)) { lost = w; }
        tadd(base + ${S_WALL}u, lost); wadd(${G_PUMP}u, lost);
        let rf = cdv(c, 13u + face);
        if (rf > 0.0) { tadd(base + ${S_RET}u, fx(f64of(lost) / P.W0 * rf)); }
        wadd(${G_EWIN}u, fx(wf / P.W0 * E));
        w = sub64(w, lost);
        if (!nz64(w)) { break; }
        var vn: f32;
        var v1: f32;
        var v2t: f32;
        if (P.wallKind == 1u) {
          vn = P.wallVt * sqrt(-2.0 * log(rnd(&s)));
          v1 = P.wallVt * normal(&s);
          v2t = P.wallVt * normal(&s);
        } else {
          let ct = sqrt(rnd(&s));
          let st = sqrt(1.0 - ct * ct);
          let ph = 2.0 * PI * rnd(&s);
          vn = v * ct; v1 = v * st * cos(ph); v2t = v * st * sin(ph);
        }
        // inward normal and tangents (kinetic.ts order): R faces (e_phi, e_Z), Z faces (e_R, e_phi)
        if (face == 0u) { vR = vn; vP = v1; vz = v2t; R = cm; }
        else if (face == 1u) { vR = -vn; vP = v1; vz = v2t; R = cp; }
        else if (face == 2u) { vz = vn; vR = v1; vP = v2t; z = zm; }
        else { vz = -vn; vR = v1; vP = v2t; z = zp; }
        if (P.wallKind == 1u) { E = (vR * vR + vP * vP + vz * vz) * P.eOverM2; }
        wadd(${G_EWOUT}u, fx(f64of(w) / P.W0 * E));
      }
    }
    // ---- roulette, or the deterministic cutoff
    let wf = f64of(w);
    if (nz64(w)) {
      let Ek = E;
      if (P.rLowU <= 0.0) {
        if (wf < P.cutU) { wadd(${G_TRUNC}u, w); wadd(${G_ETRUNC}u, fx(wf / P.W0 * Ek)); w = vec2<u32>(0u, 0u); }
      } else if (wf < P.rLowU) {
        if (rnd(&s) < wf / P.rSurvU) {
          let g = sub64(rSurvW, w);
          wadd(${G_GAIN}u, g); wadd(${G_EROUL}u, fx(-f64of(g) / P.W0 * Ek)); w = rSurvW;
        } else { wadd(${G_KILL}u, w); wadd(${G_EROUL}u, fx(wf / P.W0 * Ek)); w = vec2<u32>(0u, 0u); }
      }
    }
  }
  wadd(${G_SEGS}u, vec2<u32>(seg, 0u));
}
workgroupBarrier();
if (li < NG) {
  tadd(P.nR * P.nZ * NSL + li, vec2<u32>(atomicLoad(&W[2u * li]), atomicLoad(&W[2u * li + 1u])));
}
`,
} as const;

/** Exact integer ledger of a GPU run, in weight units (W0 per history at birth). */
export interface KineticLedgerUnits { source: bigint; absorbed: bigint; pumped: bigint; killed: bigint; gained: bigint; truncated: bigint; residual: bigint }

/** The Monte Carlo of kinetic.ts on a GPU device, for one grid. `solve` takes the same input as solveKinetic and
 * returns the same solution (plus the integer ledger). Plasma fields are uploaded on every call. */
export class GpuKinetic {
  private readonly kernel;
  private readonly params: GPUBuffer;
  private readonly owned: GPUBuffer[] = [];
  private cdBuf: GPUBuffer | null = null;
  private srcBuf: GPUBuffer | null = null;
  private tBuf: GPUBuffer | null = null;
  private cap = { cd: 0, src: 0 };
  /** Histories per dispatch at most (the batches for the error bars are the dispatches). */
  constructor(private readonly device: GPUDevice, private readonly grid: NeutralGrid2D, private readonly batchMax = 1 << 16) {
    this.kernel = defineKernel(device, SPEC as never);
    this.params = this.kernel.createUniform("P" as never, PARAMS.zeroValues() as never);
    this.owned.push(this.params);
    const nC = grid.nR * grid.nZ;
    this.tBuf = createStorageBuffer(device, (nC * NSL + NG) * 8, 0, "neutrals/kinetic-tallies");
    this.owned.push(this.tBuf);
  }

  async solve(inp: KineticInput): Promise<KineticSolution & { ledgerUnits: KineticLedgerUnits }> {
    const g = this.grid, { nR, nZ, dR, dZ, Rc, Zc, index } = g, nC = nR * nZ, dev = this.device;
    const V = (c: number) => Rc[Math.floor(c / nZ)] * dR * dZ;
    const m = inp.mass, H = inp.histories, flow = inp.flow, kLoss = inp.kLoss;
    const albedo = inp.albedo ?? (() => 1), retFrac = inp.returnFraction, wall = inp.wall ?? { kind: "keep" as const };
    const B = Math.max(1, Math.floor(inp.batches ?? 10));
    const rLow = inp.rouletteBelow ?? 0.01, rSurv = inp.rouletteSurvive ?? 0.1, cut = inp.cutoff ?? 1e-9;
    const maxSeg = Math.min(inp.maxSegments ?? 1e6, 0xffffffff);
    const seed = inp.seed ?? 12345;
    const R0 = Rc[0] - dR / 2, Z0 = Zc[0] - dZ / 2;

    // Source CDF over open cells (f64, normalised, then f32).
    const cells: number[] = [], cum: number[] = [];
    let source = 0;
    for (let c = 0; c < nC; c++) if (index[c] >= 0 && inp.S[c] > 0) { source += inp.S[c] * V(c); cells.push(c); cum.push(source); }
    const nuA = new Float64Array(nC);
    for (let c = 0; c < nC; c++) nuA[c] = inp.nuIz[c] + (kLoss ? kLoss[c] : 0);

    // Per-cell inputs and face codes (open neighbour, mirror at the top row, or a wall's albedo).
    const cd = new Float32Array(nC * CD);
    const open = (i: number, j: number) => i >= 0 && j >= 0 && i < nR && j < nZ && index[i * nZ + j] >= 0;
    for (let i = 0; i < nR; i++) for (let j = 0; j < nZ; j++) {
      const c = i * nZ + j, o = c * CD;
      if (index[c] < 0) continue;
      cd[o] = inp.nuIz[c]; cd[o + 1] = inp.nuCx[c]; cd[o + 2] = nuA[c]; cd[o + 3] = inp.Ti[c];
      if (flow) { cd[o + 4] = flow.upar[c]; cd[o + 5] = flow.bR[c]; cd[o + 6] = flow.bZ[c]; cd[o + 7] = flow.bPhi[c]; }
      cd[o + 8] = typeof inp.sourceTemp === "number" ? inp.sourceTemp : inp.sourceTemp[c];
      const cm = R0 + i * dR, cp = cm + dR, zm = Z0 + j * dZ, zp = zm + dZ;
      const faces: [number, number, number, number][] = [[i - 1, j, cm, Zc[j]], [i + 1, j, cp, Zc[j]], [i, j - 1, Rc[i], zm], [i, j + 1, Rc[i], zp]];
      faces.forEach(([ni, nj, fR, fZ], f) => {
        if (nj >= nZ) { cd[o + 9 + f] = MIRROR; return; }
        if (open(ni, nj)) { cd[o + 9 + f] = OPEN; return; }
        cd[o + 9 + f] = Math.min(1, Math.max(0, albedo(fR, fZ)));
        cd[o + 13 + f] = retFrac ? retFrac(fR, fZ) : 0;
      });
    }
    const src = new Uint32Array(Math.max(2, 2 * cells.length));
    const srcF = new Float32Array(src.buffer, 0, cells.length);
    for (let k = 0; k < cells.length; k++) { srcF[k] = cum[k] / source; src[cells.length + k] = cells[k]; }
    if (cells.length) srcF[cells.length - 1] = 1;

    const vref = Math.sqrt(E_CHARGE / m), tau0 = Math.min(dR, dZ) / vref;
    const w0 = source / H;
    const empty = (): KineticSolution & { ledgerUnits: KineticLedgerUnits } => {
      const z = () => new Float64Array(nC);
      return { n: z(), iz: z(), cx: z(), ionEnergy: z(), ionMomentum: z(), meanEnergy: z(), meanVpar: z(), wallFlux: z(), wallReturn: z(), energy: { born: 0, wallOut: 0, toIons: 0, wallIn: 0, loss: 0, roulette: 0, truncated: 0, residual: 0 }, balance: { source: 0, ionised: 0, loss: 0, pumped: 0, roulette: 0, truncated: 0, residual: 0 }, relErr: { n: z().fill(NaN), ionised: NaN }, histories: H, segments: 0, ledgerUnits: { source: 0n, absorbed: 0n, pumped: 0n, killed: 0n, gained: 0n, truncated: 0n, residual: 0n } };
    };
    if (!(source > 0) || H <= 0) return empty();

    // Upload (buffers grow as needed).
    const ensure = (key: "cd" | "src", bytes: number) => {
      if (this.cap[key] >= bytes) return;
      const old = key === "cd" ? this.cdBuf : this.srcBuf;
      old?.destroy();
      const b = createStorageBuffer(dev, bytes, 0, `neutrals/kinetic-${key}`);
      if (key === "cd") this.cdBuf = b; else this.srcBuf = b;
      this.cap[key] = bytes;
    };
    ensure("cd", cd.byteLength); ensure("src", src.byteLength);
    dev.queue.writeBuffer(this.cdBuf!, 0, cd);
    dev.queue.writeBuffer(this.srcBuf!, 0, src);
    const bound = this.kernel.bind({ P: this.params, cd: this.cdBuf!, src: this.srcBuf!, T: this.tBuf! } as never, "neutrals/kinetic");

    const base = {
      nR, nZ, nSrc: cells.length, seed: seed >>> 0, histOffset: 0, nHist: 0, maxSeg, wallKind: wall.kind === "thermal" ? 1 : 0,
      R0, Z0, dR, dZ, eOverM2: m / (2 * E_CHARGE), vref, tau0, W0,
      rLowU: rLow > 0 ? rLow * W0 : 0, rSurvU: rSurv * W0, cutU: Math.max(cut * W0, 16),
      wallVt: wall.kind === "thermal" ? Math.sqrt((wall.temp * E_CHARGE) / m) : 0,
    };

    // Accumulators: per cell slot, high and low words summed separately (exact in f64), combined at the end.
    const NW = nC * NSL;
    const hiS = new Float64Array(NW), loS = new Float64Array(NW);
    const gl = new Array<bigint>(NG).fill(0n);
    const nD = Math.max(B, Math.ceil(H / this.batchMax));
    const nBatch: Float64Array[] = [], hBatch: number[] = [], izBatch: number[] = [];
    let done = 0;
    for (let d = 0; d < nD; d++) {
      const nh = Math.floor((H * (d + 1)) / nD) - done;
      if (nh <= 0) continue;
      dev.queue.writeBuffer(this.params, 0, PARAMS.pack({ ...base, histOffset: done, nHist: nh } as never));
      const enc = dev.createCommandEncoder();
      enc.clearBuffer(this.tBuf!);
      const pass = enc.beginComputePass();
      bound.runLinear(pass, nh);
      pass.end();
      dev.queue.submit([enc.finish()]);
      const [t] = await readBuffers(dev, [{ buffer: this.tBuf!, byteLength: (NW + NG) * 8 }], "u32");
      const ti = new Int32Array(t.buffer, t.byteOffset, t.length);
      const nb = new Float64Array(nC);
      let izb = 0;
      for (let k = 0; k < NW; k++) { hiS[k] += ti[2 * k + 1]; loS[k] += t[2 * k]; }
      for (let c = 0; c < nC; c++) {
        const k = c * NSL;
        const abs = ti[2 * (k + S_ABS) + 1] * 2 ** 32 + t[2 * (k + S_ABS)];
        if (nuA[c] > 0) { nb[c] = abs / W0 / nuA[c]; izb += (abs / W0) * (inp.nuIz[c] / nuA[c]); }
        else nb[c] = ((ti[2 * (k + S_TRK) + 1] * 2 ** 32 + t[2 * (k + S_TRK)]) / FX) * tau0;
      }
      for (let q = 0; q < NG; q++) gl[q] += (BigInt(ti[2 * (NW + q) + 1]) << 32n) + BigInt(t[2 * (NW + q)]);
      nBatch.push(nb); hBatch.push(nh); izBatch.push(izb);
      done += nh;
    }

    // Per-cell results, per history, then to physical units (w0 per history).
    const val = (c: number, s: number) => hiS[c * NSL + s] * 2 ** 32 + loS[c * NSL + s];
    const n = new Float64Array(nC), iz = new Float64Array(nC), cx = new Float64Array(nC), eI = new Float64Array(nC), mI = new Float64Array(nC);
    const meanEnergy = new Float64Array(nC), meanVpar = new Float64Array(nC), wallFlux = new Float64Array(nC), wallReturn = new Float64Array(nC);
    const relN = new Float64Array(nC).fill(NaN);
    let ionised = 0, loss = 0;
    for (let c = 0; c < nC; c++) {
      if (index[c] < 0) continue;
      const vol = V(c);
      const wt = nuA[c] > 0 ? val(c, S_ABS) / W0 : val(c, S_TRK) / FX; // normaliser of the track-weighted means
      const track = nuA[c] > 0 ? val(c, S_ABS) / W0 / nuA[c] : (val(c, S_TRK) / FX) * tau0; // birth weights x s
      if (nuA[c] > 0) { const a = (val(c, S_ABS) / W0) * w0; ionised += (a * inp.nuIz[c]) / nuA[c]; loss += (a * (nuA[c] - inp.nuIz[c])) / nuA[c]; }
      n[c] = (track * w0) / vol;
      iz[c] = inp.nuIz[c] * n[c];
      cx[c] = ((val(c, S_CX) / FX) * w0) / vol;
      eI[c] = ((val(c, S_EION) / FX) * w0 * E_CHARGE) / vol;
      mI[c] = ((val(c, S_MION) / FX) * w0 * m * vref) / vol;
      meanEnergy[c] = wt > 0 ? val(c, S_ETRK) / FX / wt : 0;
      meanVpar[c] = wt > 0 ? ((val(c, S_VTRK) / FX) * vref) / wt : 0;
      wallFlux[c] = (val(c, S_WALL) / W0) * w0;
      wallReturn[c] = (val(c, S_RET) / FX) * w0;
      // batch error: each dispatch's estimate of the per-history mean
      const ys = nBatch.map((nb, d) => (nb[c] / hBatch[d]) * H);
      if (n[c] > 0 && ys.length > 1) {
        const mu = ys.reduce((a, b) => a + b, 0) / ys.length;
        const v = ys.reduce((a, b) => a + (b - mu) ** 2, 0) / (ys.length - 1) / ys.length;
        relN[c] = mu > 0 ? Math.sqrt(v) / mu : NaN;
      }
    }
    const ys = izBatch.map((x, d) => (x / hBatch[d]) * H);
    const muI = ys.reduce((a, b) => a + b, 0) / ys.length;
    const relI = ys.length > 1 && muI > 0 ? Math.sqrt(ys.reduce((a, b) => a + (b - muI) ** 2, 0) / (ys.length - 1) / ys.length) / muI : NaN;

    const units = (q: number) => Number(gl[q]) / W0 * w0; // integer slots
    const eunit = (q: number) => Number(BigInt.asIntN(64, gl[q])) / FX * w0 * E_CHARGE; // fixed-point energy slots (W)
    const sourceU = BigInt(H) * BigInt(W0);
    const L: KineticLedgerUnits = {
      source: sourceU, absorbed: gl[G_ABS], pumped: gl[G_PUMP], killed: gl[G_KILL], gained: gl[G_GAIN], truncated: gl[G_TRUNC],
      residual: sourceU - (gl[G_ABS] + gl[G_PUMP] + gl[G_KILL] - gl[G_GAIN] + gl[G_TRUNC]),
    };
    const pumped = units(G_PUMP), roulette = units(G_KILL) - units(G_GAIN), truncated = units(G_TRUNC);
    const energy = { born: eunit(G_EBORN), wallOut: eunit(G_EWOUT), toIons: eunit(G_EION), wallIn: eunit(G_EWIN), loss: eunit(G_ELOSS), roulette: eunit(G_EROUL), truncated: eunit(G_ETRUNC), residual: 0 };
    energy.residual = energy.born + energy.wallOut - (energy.toIons + energy.wallIn + energy.loss + energy.roulette + energy.truncated);
    return {
      n, iz, cx, ionEnergy: eI, ionMomentum: mI, meanEnergy, meanVpar, wallFlux, wallReturn, energy,
      balance: { source, ionised, loss, pumped, roulette, truncated, residual: source - (ionised + loss + pumped + roulette + truncated) },
      relErr: { n: relN, ionised: relI }, histories: H, segments: Number(gl[G_SEGS]), ledgerUnits: L,
    };
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
    this.cdBuf?.destroy(); this.srcBuf?.destroy();
    this.cdBuf = this.srcBuf = null;
  }
}
