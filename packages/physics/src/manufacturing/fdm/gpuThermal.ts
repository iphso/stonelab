// The part-scale print thermal solve (thermal.ts) on the GPU, f32, the whole time loop resident.
//
// Same discretization as the CPU reference, step for step: Backward Euler, voxels entering when deposited, convection
// plus linearized radiation on every face against air, the bed under layer 0. What makes it fast:
//  - Cells are stored in deposit order, so the cells present at any step are a prefix [0, nAct) of the arrays: each
//    step solves only what has been printed (the hook: 200 k of a 777 k grid at the end, fewer before), and a voxel's
//    neighbours are an index table, with "is it there yet" = index < nAct.
//  - Each step's system is solved by Chebyshev-accelerated Jacobi with a fixed iteration count, so a step is one
//    dispatch per iteration: no dot products, no convergence flag, no readback until the end. The count comes from a
//    bound on the Jacobi iteration's spectral radius, rho <= max over cells of sum g / (sum g + C/dt + bed) (all
//    neighbours present, air left out: both only lower it), and the operator is symmetric, so after K iterations the
//    error in the step's change is at most 1 / T_K(1/rho) of the warm start's (Chebyshev polynomial T): K is chosen for
//    `tol`. At the print's time steps the system is strongly diagonally dominant (hook, dt 1 s: rho 0.86, K 22).
// Records what the weld model reads: the temperature of the voxel already there when another bead lands beside it
// (`landing`, same convention as ThermalState), the final field and each voxel's peak. No energy audit and no
// interfaceRate integral (the CPU reference has both); test/manufacturing/gpu/thermal.test.ts checks it against it.

import { createStorageBuffer, defineKernel, readBuffers, uniformStruct } from "webgpu-compute-kit";
import type { Deposit } from "./deposit.js";
import { SIGMA, type ThermalOptions, type ThermalState } from "./thermal.js";

const WG = 256;
/** Scalars: the step counter and the present cell count; per-step parameters from P0 on, 4 words a step. */
const S = { STEP: 0, NACT: 1, P0: 4 } as const;
/** Cell record, 16 words: neighbours (-x +x -y +y -z +z; -1 none or never filled, -2 the bed), their conductances,
 *  heat capacity, deposit theta, bead, bed conductance. */
const CELL_WGSL = `struct Cell { nb: array<i32, 6>, g: array<f32, 6>, C: f32, th0: f32, bead: i32, gBed: f32 }`;

const U = uniformStruct([["Tinf", "f32"], ["K0", "f32"], ["dt", "f32"], ["area", "f32"], ["rk", "f32"], ["emis", "f32"], ["thBed", "f32"], ["pad", "f32"]] as const);
const UB = { U: { uniform: U, structName: "Uni" } } as const;

/** Start of a step: new cells (their deposit temperature, and the landing record on each face with an earlier cell of
 *  another bead), the peak so far, and the step's system: diagonal (with this step's air loss) and right side. */
const ASSEMBLE = {
  label: "fdm-thermal/assemble", workgroupSize: WG,
  bindings: { ...UB, sc: { storage: "array<f32>", access: "read_write" }, cells: { storage: "array<Cell>" }, x: { storage: "array<f32>", access: "read_write" }, db: { storage: "array<vec2f>", access: "read_write" }, land: { storage: "array<f32>", access: "read_write" }, peak: { storage: "array<f32>", access: "read_write" } },
  preamble: CELL_WGSL,
  body: /* wgsl */ `
let base = ${S.P0}u + 4u * u32(sc[${S.STEP}]);
let p = bitcast<u32>(sc[base]); let n = bitcast<u32>(sc[base + 1u]); let h = sc[base + 2u];
if (index == 0u) { sc[${S.NACT}] = bitcast<f32>(n); }
let c = index;
if (c >= n) { return; }
let e = cells[c];
var th = x[c];
if (c >= p) {
  th = e.th0; x[c] = th; peak[c] = th;
  for (var d = 0u; d < 6u; d++) {
    let q = e.nb[d];
    if (q < 0 || u32(q) >= c) { continue; }
    if (cells[q].bead == e.bead) { continue; }
    land[6u * c + d] = select(cells[q].th0, x[q], u32(q) < p) + U.Tinf;
  }
} else { peak[c] = max(peak[c], th); }
var gs = 0.0; var exposed = 0.0;
for (var d = 0u; d < 6u; d++) {
  let q = e.nb[d];
  if (q == -2) { continue; }
  if (q < 0 || u32(q) >= n) { exposed += 1.0; } else { gs += e.g[d]; }
}
let Ts = th + U.K0;
let hr = U.emis * ${SIGMA} * (Ts * Ts + U.K0 * U.K0) * (Ts + U.K0);
let gAir = exposed * U.area / (U.rk + 1.0 / max(h + hr, 1e-12));
let cdt = e.C / U.dt;
db[c] = vec2f(gs + cdt + gAir + e.gBed, cdt * th + e.gBed * U.thBed);`,
} as const;

/** One Chebyshev-Jacobi iteration: out = w (J(in) - out) + out, J(x) = (b + sum g x_nb) / diag. `it.y` = 1 on a step's
 *  last iteration: moves the step counter (nothing in this dispatch reads it). */
const CHEB = {
  label: "fdm-thermal/cheb", workgroupSize: WG,
  bindings: { it: { uniform: "vec4f" }, sc: { storage: "array<f32>", access: "read_write" }, cells: { storage: "array<Cell>" }, db: { storage: "array<vec2f>" }, xin: { storage: "array<f32>" }, xout: { storage: "array<f32>", access: "read_write" } },
  preamble: CELL_WGSL,
  body: /* wgsl */ `
let n = bitcast<u32>(sc[${S.NACT}]);
if (index == 0u && it.y != 0.0) { sc[${S.STEP}] += 1.0; }
let c = index;
if (c >= n) { return; }
let e = cells[c];
var s = db[c].y;
for (var d = 0u; d < 6u; d++) {
  let q = e.nb[d];
  if (q < 0 || u32(q) >= n) { continue; }
  s += e.g[d] * xin[q];
}
let J = s / db[c].x;
let w = it.x;
xout[c] = select(w * (J - xout[c]) + xout[c], J, w == 1.0);`,
} as const;

const PEAK = {
  label: "fdm-thermal/peak", workgroupSize: WG,
  bindings: { sc: { storage: "array<f32>" }, x: { storage: "array<f32>" }, peak: { storage: "array<f32>", access: "read_write" } },
  body: `if (index >= bitcast<u32>(sc[${S.NACT}])) { return; }\npeak[index] = max(peak[index], x[index]);`,
} as const;

export interface GpuThermalOptions extends Omit<ThermalOptions, "interfaceRate" | "onStep" | "tol"> {
  /** Error left in each step's temperature change, relative to the warm start's (default 1e-5). */
  tol?: number;
  /** Steps per submit; between submits the caller hears progress (and a page keeps its frame rate). */
  chunk?: number;
  onProgress?: (t: number, tEnd: number) => void | Promise<void>;
}

export interface GpuThermalResult extends Pick<ThermalState, "T" | "active" | "peak" | "landing" | "steps"> {
  /** Spectral radius bound, iterations per step, dispatches encoded, wall time (ms). */
  rho: number; iterations: number; dispatches: number; ms: number;
}

/** Deposit order and neighbour table: the cells the solve will ever see, in the order the CPU reference activates them. */
export function thermalCells(d: Deposit, o: Pick<ThermalOptions, "material" | "bed" | "Tinf">) {
  const { nx, ny, nz, h: dx } = d.grid, n = nx * ny * nz, nxy = nx * ny;
  const order = Array.from({ length: n }, (_, c) => c).filter((c) => d.phi[c]! > 1e-6 && d.tFirst[c]! < Infinity).sort((a, b) => d.tFirst[a]! - d.tFirst[b]!);
  const m = order.length, pos = new Int32Array(n).fill(-1);
  order.forEach((c, i) => (pos[c] = i));
  const { k, rho, cp } = o.material;
  const bedG = o.bed ? (dx * dx) / (dx / (2 * k) + 1 / o.bed.hc) : 0;
  const rec = new ArrayBuffer(m * 64), I = new Int32Array(rec), F = new Float32Array(rec), gSum = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    const c = order[i]!, ci = c % nx, cj = Math.floor(c / nx) % ny, ck = Math.floor(c / nxy);
    const nb = [ci > 0 ? c - 1 : -1, ci < nx - 1 ? c + 1 : -1, cj > 0 ? c - nx : -1, cj < ny - 1 ? c + nx : -1, ck > 0 ? c - nxy : -1, ck < nz - 1 ? c + nxy : -1];
    for (let a = 0; a < 6; a++) {
      const q = nb[a]!, j = q >= 0 ? pos[q]! : -1;
      I[16 * i + a] = a === 4 && ck === 0 && o.bed ? -2 : j;
      const g = j >= 0 ? (2 * k * dx) / (1 / d.phi[c]! + 1 / d.phi[q]!) : 0;
      F[16 * i + 6 + a] = g; gSum[i] += g;
    }
    F[16 * i + 12] = d.phi[c]! * rho * cp * dx ** 3;
    F[16 * i + 13] = d.T[c]! - o.Tinf;
    I[16 * i + 14] = d.bead[c]!;
    F[16 * i + 15] = ck === 0 && o.bed ? bedG : 0;
  }
  /** Jacobi spectral radius bound at time step dt. */
  const rhoBound = (dt: number) => { let r = 0; for (let i = 0; i < m; i++) { const s = gSum[i]!; r = Math.max(r, s / (s + F[16 * i + 12]! / dt + F[16 * i + 15]!)); } return r; };
  return { order, pos, rec, I, F, m, rhoBound };
}

/** Chebyshev weights for K iterations at spectral radius bound rho (Golub & Varga's semi-iterative method). */
export function chebyshev(rho: number, tol: number): number[] {
  const K = rho <= 0 ? 2 : 2 * Math.max(1, Math.ceil(Math.acosh(1 / tol) / Math.acosh(1 / rho) / 2));
  const w = [1, 2 / (2 - rho * rho)];
  while (w.length < K) w.push(1 / (1 - (rho * rho * w[w.length - 1]!) / 4));
  return w.slice(0, K);
}

export async function solveThermalGpu(device: GPUDevice, d: Deposit, o: GpuThermalOptions): Promise<GpuThermalResult> {
  const t0 = performance.now();
  const { nx, ny, nz, h: dx } = d.grid, n = nx * ny * nz;
  const { order, I, rec, m, rhoBound } = thermalCells(d, o);
  const dt = o.dt, N = Math.round(o.tEnd / dt);
  const rho = rhoBound(dt), w = chebyshev(rho, o.tol ?? 1e-5), K = w.length;
  // Per step: cells present before and after it, convection.
  const P = new Uint32Array(S.P0 + 4 * (N + 1)), Pf = new Float32Array(P.buffer), na = new Int32Array(N + 1);
  for (let s = 1, c = 0; s <= N; s++) {
    const t = s * dt;
    P[S.P0 + 4 * s] = c;
    while (c < m && d.tFirst[order[c]!]! <= t) c++;
    P[S.P0 + 4 * s + 1] = c; na[s] = c;
    Pf[S.P0 + 4 * s + 2] = typeof o.h === "number" ? o.h : o.h(t);
  }
  const first = na.findIndex((c, s) => s > 0 && c > 0);
  Pf[S.STEP] = first;

  const buf = (len: number) => createStorageBuffer(device, Math.max(16, len * 4));
  const cells = createStorageBuffer(device, Math.max(64, m * 64));
  device.queue.writeBuffer(cells, 0, rec);
  const sc = buf(P.length), xA = buf(m), xB = buf(m), db = buf(2 * m), peak = buf(m), land = buf(6 * m);
  device.queue.writeBuffer(sc, 0, P);
  device.queue.writeBuffer(land, 0, new Float32Array(6 * m).fill(-1e30));

  const kA = defineKernel(device, ASSEMBLE);
  const uni = kA.createUniform("U", { Tinf: o.Tinf, K0: o.Tinf + 273.15, dt, area: dx * dx * (o.areaFactor ?? 1), rk: dx / (2 * o.material.k), emis: o.material.emissivity, thBed: o.bed ? o.bed.T - o.Tinf : 0, pad: 0 });
  const assemble = kA.bind({ U: uni, sc, cells, x: xA, db, land, peak }, "assemble");
  const kC = defineKernel(device, CHEB);
  const iters = w.map((wk, k) => {
    const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(u, 0, new Float32Array([wk, k === K - 1 ? 1 : 0, 0, 0]));
    // x_0 (the last step's field) is in A; even k: A -> B, odd k: B -> A (in place over x_{k-1}); K even ends in A.
    return { u, b: kC.bind({ it: u, sc, cells, db, xin: k & 1 ? xB : xA, xout: k & 1 ? xA : xB }, `cheb ${k}`) };
  });
  const pk = defineKernel(device, PEAK).bind({ sc, x: xA, peak }, "peak");

  const chunk = o.chunk ?? 100;
  let dispatches = 0;
  if (first > 0) for (let s0 = first; s0 <= N; s0 += chunk) {
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    for (let s = s0; s <= Math.min(N, s0 + chunk - 1); s++) {
      assemble.runLinear(pass, na[s]!);
      for (const it of iters) it.b.runLinear(pass, na[s]!);
      dispatches += 1 + K;
    }
    if (s0 + chunk > N) { pk.runLinear(pass, na[N]!); dispatches++; }
    pass.end();
    device.queue.submit([enc.finish()]);
    if (o.onProgress) { await device.queue.onSubmittedWorkDone(); await o.onProgress(Math.min(N, s0 + chunk - 1) * dt, N * dt); }
  }
  const [xs, ps, ls] = (await readBuffers(device, [{ buffer: xA, byteLength: m * 4 }, { buffer: peak, byteLength: m * 4 }, { buffer: land, byteLength: 24 * m }])) as [Float32Array, Float32Array, Float32Array];
  for (const b of [xA, xB, db, peak, land, sc, cells, ...iters.map((i) => i.u)]) b.destroy();

  const T = new Float64Array(n).fill(o.Tinf), pkT = new Float64Array(n).fill(-Infinity), active = new Uint8Array(n);
  const landing: [Float64Array, Float64Array, Float64Array] = [new Float64Array(n).fill(NaN), new Float64Array(n).fill(NaN), new Float64Array(n).fill(NaN)];
  for (let i = 0; i < (na[N] ?? 0); i++) {
    const c = order[i]!;
    active[c] = 1; T[c] = xs[i]! + o.Tinf; pkT[c] = ps[i]! + o.Tinf;
    for (let a = 0; a < 6; a++) {
      const v = ls[6 * i + a]!;
      if (v < -1e29) continue;
      const q = order[I[16 * i + a]!]!; // the earlier neighbour; the face is the lower one of the higher grid cell
      landing[a >> 1]![a & 1 ? q : c] = v;
    }
  }
  return { T, active, peak: pkT, landing, steps: N, rho, iterations: K, dispatches, ms: performance.now() - t0 };
}
