
// Head-to-head: the three GPU MG-CG Poisson solvers on identical problems, to the same true (f64) residual.
import { requestComputeDevice, GridPoissonSolver, type GridPoissonOptions, PipelineCache, createStorageBuffer, readBuffers, poissonReference as ref } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu, describeNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { PeriodicPoisson } from "../src/solver3d/poisson.js";
import { coarsenHierarchy, MASK, type PoissonLevel } from "../src/solver3d/geometry.js";
import { GpuStencilSolver } from "../src/stencil/gpuStencil.js";
import { buildMg, type Level as SLevel } from "../src/stencil/mg.js";
const sel = await selectNvidiaGpu(1, 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] });
console.log(describeNvidiaGpu(sel.load), "features:", [...device.features].join(","));
type P = { name: string; L: any; singular: boolean; b: Float32Array };
const D = (n: number): [number, number, number] => [n, n, n];
function rhs(L: any, singular: boolean) {
  const [nx, ny, nz] = L.dims, r = ref.randomRhs(L, 7), n = nx * ny * nz;
  for (let c = 0; c < n; c++) if (L.flags[c]) { const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny)); r[c] = 0.5 * r[c]! + Math.cos(Math.PI * (i + .5) / nx) * Math.cos(2 * Math.PI * (j + .5) / ny) + Math.sin(2 * Math.PI * (k + .5) / nz) * 0.7; }
  if (singular) { let m = 0, u = 0; for (let c = 0; c < n; c++) if (L.flags[c]) { m += r[c]!; u++; } m /= u; for (let c = 0; c < n; c++) if (L.flags[c]) r[c]! -= m; }
  return r;
}
const mk = (name: string, L: any, singular: boolean): P => ({ name, L, singular, b: rhs(L, singular) });
const buf = (a: Float32Array | Uint32Array) => { const g = createStorageBuffer(device, a.byteLength); device.queue.writeBuffer(g, 0, a as any); return g; };
interface S { name: string; reset(): void; encode(e: GPUCommandEncoder, it: number): void; x: GPUBuffer }
const inPass = (e: GPUCommandEncoder, f: (p: GPUComputePassEncoder) => void) => { const p = e.beginComputePass(); f(p); p.end(); };
function kit(p: P, name = "kit", extra: Partial<GridPoissonOptions> = {}): S {
  const n = p.b.length, b = buf(p.b), x = buf(new Float32Array(n)), zero = new Float32Array(n);
  const s = new GridPoissonSolver(device, new PipelineCache(device), p.L.dims, { beta: buf(p.L.beta), flags: buf(Uint32Array.from(p.L.flags)), rhs: b, x }, { preconditioner: "multigrid", maxIterations: 8, relativeRz: 1e-30, singular: p.singular, ...(p.L.periodic ? { periodic: p.L.periodic } : {}), ...extra });
  return { name, x, reset: () => { device.queue.writeBuffer(b, 0, p.b as any); device.queue.writeBuffer(x, 0, zero); }, encode: (e, it) => { s.maxIterations = it; inPass(e, (q) => s.encode(q)); } };
}
function s3d(p: P, preSmooth = 1, dense = false): S {
  const [nx, ny, nz] = p.L.dims, n = nx * ny * nz, coef = new Float32Array(4 * n), mask = new Uint32Array(n);
  const f = (a: number, i: number, j: number, k: number) => { const per = p.L.periodic?.[a]; const idx = [i, j, k][a]!; if (idx === 0 && !per) return 0; return p.L.beta[ref.faceIndex(p.L.dims, a, i, j, k)]!; };
  for (let c = 0; c < n; c++) { const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny)); for (let a = 0; a < 3; a++) coef[4 * c + a] = f(a, i, j, k); mask[c] = (coef[4 * c]! ? MASK.U : 0) | (coef[4 * c + 1]! ? MASK.V : 0) | (coef[4 * c + 2]! ? MASK.W : 0) | (p.L.flags[c] ? MASK.UNKNOWN | MASK.CENTRE : 0); }
  let u = 0;
  for (let c = 0; c < n; c++) { const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny)); const ip = (i + 1) % nx + nx * (j + ny * k), jp = i + nx * ((j + 1) % ny + ny * k), kp = i + nx * (j + ny * ((k + 1) % nz)); coef[4 * c + 3] = coef[4 * c]! + coef[4 * ip]! + coef[4 * c + 1]! + coef[4 * jp + 1]! + coef[4 * c + 2]! + coef[4 * kp + 2]!; if (coef[4 * c + 3]! > 0) u++; }
  const fine: PoissonLevel = { dims: [nx, ny, nz], factor: [1, 1, 1], coef, dir: new Float32Array(n), unknowns: u, singular: true };
  const h = coarsenHierarchy(fine, 1, 1), b = buf(p.b), x = buf(new Float32Array(n)), zero = new Float32Array(n);
  const s = new PeriodicPoisson(device, h, x, b, { tol: 1e-12, maxIter: 8, preSmooth, coarsestSweeps: 16 }, dense ? undefined : { mask: buf(mask), h: 1, hz: 1 });
  return { name: "solver3d/pre" + preSmooth, x, reset: () => { device.queue.writeBuffer(b, 0, p.b as any); device.queue.writeBuffer(x, 0, zero); }, encode: (e, it) => inPass(e, (q) => s.encode(q, it)) };
}
function stencil(p: P): S {
  const [nx, ny, nz] = p.L.dims, n = nx * ny * nz;
  const L: SLevel = { nx, ny, nz, gx: new Float64Array((nx + 1) * ny * nz), gy: new Float64Array(nx * (ny + 1) * nz), gz: new Float64Array(nx * ny * (nz + 1)), gb: new Float64Array(n), diag: new Float64Array(n) };
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k), B = (a: number, I: number, J: number, K: number) => p.L.beta[ref.faceIndex(p.L.dims, a, I, J, K)]!;
    if (i > 0) L.gx[i + (nx + 1) * (j + ny * k)] = B(0, i, j, k); if (j > 0) L.gy[i + nx * (j + (ny + 1) * k)] = B(1, i, j, k); if (k > 0) L.gz[c] = B(2, i, j, k);
    if (j === ny - 1) L.gb[c]! += B(1, i, ny, k);
    L.diag[c] = B(0, i, j, k) + B(0, i + 1, j, k) + B(1, i, j, k) + B(1, i, j + 1, k) + B(2, i, j, k) + B(2, i, j, k + 1);
  }
  const s = new GpuStencilSolver(device, buildMg(L).levels, { smoother: "rbgs" });
  return { name: "stencil", x: s.x, reset: () => device.queue.writeBuffer(s.r, 0, p.b as any), encode: (e, it) => s.encodeCg(e, it, 1e-12) };
}
const qs = device.createQuerySet({ type: "timestamp", count: 2 }), qb = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const dummy = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: "@compute @workgroup_size(1) fn main() {}" }) } });
async function time(s: S, it: number) {
  s.reset(); const e = device.createCommandEncoder();
  let q = e.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } }); q.setPipeline(dummy); q.dispatchWorkgroups(1); q.end();
  s.encode(e, it);
  q = e.beginComputePass({ timestampWrites: { querySet: qs, endOfPassWriteIndex: 1 } }); q.setPipeline(dummy); q.dispatchWorkgroups(1); q.end();
  e.resolveQuerySet(qs, 0, 2, qb, 0); const r = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); e.copyBufferToBuffer(qb, 0, r, 0, 16);
  device.queue.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); const t = new BigUint64Array(r.getMappedRange()); const ms = Number(t[1]! - t[0]!) / 1e6; r.unmap(); r.destroy(); return ms;
}
const med = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1]!;
const out: any[] = [];
const cases: [P, ((p: P) => S)[]][] = [];
const kits: ((p: P) => S)[] = [(p) => kit(p), (p) => kit(p, "kit/rbgs1", { smoother: "rbgs", sweeps: 1 }), (p) => kit(p, "kit/rbgs2", { smoother: "rbgs", sweeps: 2 })];
const sizes = (process.argv.slice(2).map(Number).filter(Boolean).length ? process.argv.slice(2).map(Number).filter(Boolean) : [64, 96, 128]);
for (const N of sizes) {
  cases.push([mk("sealed " + N, ref.syntheticProblem(D(N)), true), [...kits, (p) => s3d(p, 2), stencil]]);
  cases.push([mk("open " + N, ref.syntheticProblem(D(N), { open: true }), false), [...kits, stencil]]);
  cases.push([mk("sealed 800:1 " + N, ref.syntheticProblem(D(N), { airDensity: 800 }), true), [...kits, (p) => s3d(p, 2, true), stencil]]);
  cases.push([mk("open 1:800 " + N, ref.syntheticProblem(D(N), { airDensity: 1 / 800, open: true }), false), [...kits, stencil]]);
  if (N % 32 === 0) cases.push([mk("pipe " + N, ref.periodicProblem(D(N), { radius: N / 2 - 2 }), true), [...kits, (p) => s3d(p, 2)]]);
}
for (const [p, mks] of cases) {
  const ss = mks.map((m) => m(p)), need: Record<string, number[]> = {};
  for (const s of ss) {
    const curve: [number, number][] = [];
    for (const it of [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 19, 24, 30, 40]) {
      s.reset(); const e = device.createCommandEncoder(); s.encode(e, it); device.queue.submit([e.finish()]);
      const [x] = await readBuffers(device, [{ buffer: s.x, byteLength: p.b.length * 4 }]);
      curve.push([it, ref.relativeResidual(p.L, p.b, x!, p.singular)]); if (curve.at(-1)![1] < 5e-6) break;
    }
    need[s.name] = [1e-3, 1e-5].map((t) => curve.find((c) => c[1] <= t)?.[0] ?? NaN);
    (need as any)[s.name].best = Math.min(...curve.map((c) => c[1]));
  }
  const T: Record<string, number[][]> = {}; for (const s of ss) T[s.name] = [[], []];
  for (let r = 0; r < 14; r++) for (const s of ss) for (const q of [0, 1]) if (need[s.name]![q]! > 0) { const ms = await time(s, need[s.name]![q]!); if (r > 1) T[s.name]![q]!.push(ms); }
  for (const s of ss) { const row = { case: p.name, solver: s.name, it1e3: need[s.name]![0], ms1e3: +med(T[s.name]![0]!)?.toFixed(2), it1e5: need[s.name]![1], ms1e5: +(med(T[s.name]![1]!) ?? NaN).toFixed(2), best: (need as any)[s.name].best.toExponential(1) }; out.push(row); console.log(JSON.stringify(row)); }
}
process.exit(0);
