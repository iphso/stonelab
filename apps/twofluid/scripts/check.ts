// npm run check [-- --only=droplet,pool,dambreak] [--gpu=auto]
//
// The WebGPU two-fluid solver in Node (Dawn), against the same checks as the Python
// reference (tests/test_twofluid3d.py): a lone sub-grid droplet reaching the drag closure's
// terminal slip, a still pool staying still, and the square-column dam break against
// Martin & Moyce (1952). Exit status 1 when a check fails.
import { PipelineCache, requestComputeDevice } from "webgpu-compute-kit";
import { describeNvidiaGpu, installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { boxParticles, TwoFluidSolver, type TwoFluidParams } from "../../../packages/physics/src/twofluid/index.js";

const args = Object.fromEntries(
  process.argv.slice(2).map((a) => {
    const [k, ...v] = a.replace(/^--/, "").split("=");
    return [k!, v.length ? v.join("=") : "true"];
  }),
);
const only = args.only ? args.only.split(",") : null;

const { load } = await selectNvidiaGpu(args.gpu && args.gpu !== "auto" ? Number(args.gpu) : "auto");
await installNodeWebGpu();
const { device, adapter } = await requestComputeDevice({
  requiredLimits: { maxStorageBufferBindingSize: 128 << 20, maxBufferSize: 256 << 20 },
  onUncapturedError: (e) => {
    console.error("WebGPU error:", e.message);
    process.exit(1);
  },
});
console.log(`GPU: ${adapter.info.vendor} ${adapter.info.architecture}, ${describeNvidiaGpu(load)}`);
const pc = new PipelineCache(device);
let failed = 0;
function report(name: string, value: number, ok: boolean, note: string): void {
  console.log(`  ${ok ? "ok  " : "FAIL"} ${name}: ${+value.toPrecision(5)} ${note}`);
  if (!ok) failed++;
}

const G = 9.81;
function terminalVelocity(r: number, rhoP: number, rhoF: number, mu: number, law: "paper" | "schiller_naumann"): number {
  const drag = (u: number) => {
    const stokes = (9 * mu) / (2 * r * r);
    if (law === "paper") return stokes + (3 * rhoF * u) / (8 * r);
    return stokes * (1 + 0.15 * ((2 * r * rhoF * u) / mu) ** 0.687);
  };
  let lo = 0;
  let hi = 100;
  for (let i = 0; i < 200; i++) {
    const m = 0.5 * (lo + hi);
    if (drag(m) * m < Math.abs(rhoP - rhoF) * G) lo = m;
    else hi = m;
  }
  return 0.5 * (lo + hi);
}

/** Trilinear sample of face field (axis a) at X, clamped (as the kernels do). */
function sampleFace(f: Float32Array, sim: TwoFluidSolver, a: number, X: number[]): number {
  const [nx, ny, nz] = sim.dims;
  const n = [nx, ny, nz];
  n[a]!++;
  const base = a === 0 ? 0 : a === 1 ? (nx + 1) * ny * nz : (nx + 1) * ny * nz + nx * (ny + 1) * nz;
  const i0: number[] = [];
  const fr: number[] = [];
  for (let b = 0; b < 3; b++) {
    const g = Math.min(Math.max(X[b]! / sim.h - (b === a ? 0 : 0.5), 0), n[b]! - 1);
    const lo = Math.min(Math.floor(g), Math.max(n[b]! - 2, 0));
    i0.push(lo);
    fr.push(g - lo);
  }
  let s = 0;
  for (let q = 0; q < 8; q++) {
    const o = [q & 1, (q >> 1) & 1, (q >> 2) & 1];
    let w = 1;
    const c: number[] = [];
    for (let b = 0; b < 3; b++) {
      w *= o[b] ? fr[b]! : 1 - fr[b]!;
      c.push(Math.min(i0[b]! + o[b]!, n[b]! - 1));
    }
    s += w * f[base + c[0]! + n[0]! * (c[1]! + n[1]! * c[2]!)]!;
  }
  return s;
}

async function droplet(dMm: number, law: "paper" | "schiller_naumann", openSides = "y+"): Promise<void> {
  const h = 0.2;
  const sim = new TwoFluidSolver(device, pc, [6, 60, 6], h, { drag: law, dtMax: 0.01, openSides }, 64);
  const r = dMm / 2000;
  // a sub-grid droplet, as in the Python test: V = 1e-4 h^3, drag radius r
  sim.spawn(new Float32Array([3 * h, 11.5, 3 * h, 1e-4 * h ** 3]), new Float32Array([0, 0, 0, 0]), new Float32Array([r]));
  while (sim.time < 2.5) sim.step(Math.min(0.01, (sim.params.cfl * h) / Math.max(1e-6, 8)));
  const pos = new Float32Array(await sim.read(sim.positions, 16));
  const vel = new Float32Array(await sim.read(sim.velocities, 16));
  const ua = new Float32Array(await sim.read(sim.ua, sim.numFaces * 4));
  const slip = vel[1]! - sampleFace(ua, sim, 1, [pos[0]!, pos[1]!, pos[2]!]);
  const ref = terminalVelocity(r, 1000, 1.2, 1.81e-5, law);
  report(`droplet ${dMm} mm ${law}${openSides !== "y+" ? " (all sides open)" : ""}: slip / terminal`, -slip / ref, Math.abs(-slip / ref - 1) < 0.02, `(slip ${(-slip).toFixed(4)} m/s, closure ${ref.toFixed(4)})`);
  sim.destroy();
}

async function pool(): Promise<void> {
  const h = 0.02;
  const sim = new TwoFluidSolver(device, pc, [16, 16, 16], h, { openSides: "y+" }, 1 << 14);
  const { positions, velocities } = boxParticles([0, 0, 0], [0.32, 0.12, 0.32], h / 2, 0.3);
  sim.spawn(positions, velocities);
  while (sim.time < 0.5) sim.step(sim.chooseDt(), true), await sim.settle();
  const s = sim.stats;
  report("still pool: max speed (water and air) after 0.5 s", s.maxSpeed, s.maxSpeed < 0.05, "m/s (< 0.05)");
  const pos = new Float32Array(await sim.read(sim.positions, sim.numParticles * 16));
  let top = 0;
  let vol = 0;
  for (let i = 0; i < sim.numParticles; i++) {
    top = Math.max(top, pos[i * 4 + 1]!);
    vol += pos[i * 4 + 3]!;
  }
  report("still pool: highest particle", top, top < 0.14, "m (< 0.14)");
  report("still pool: live particles", s.live, s.live === positions.length / 4, `of ${positions.length / 4}`);
  sim.destroy();
}

const MARTIN_MOYCE: [number, number][] = [
  [1.11, 0.43], [1.22, 0.62], [1.44, 0.8], [1.67, 0.97], [1.89, 1.14], [2.11, 1.29], [2.33, 1.45],
  [2.56, 1.62], [2.78, 1.76], [3.0, 1.93], [3.22, 2.07], [3.44, 2.24], [3.67, 2.4], [3.89, 2.54],
  [4.11, 2.71], [4.33, 2.87], [4.56, 3.04],
];
function interp(x: number, xs: number[], ys: number[]): number {
  if (x <= xs[0]!) return ys[0]!;
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]!) return ys[i - 1]! + ((x - xs[i - 1]!) / (xs[i]! - xs[i - 1]!)) * (ys[i]! - ys[i - 1]!);
  return ys[ys.length - 1]!;
}

async function dambreak(k: number): Promise<void> {
  const a = 2.25 * 0.0254;
  const h = a / k;
  const dims: [number, number, number] = [6 * k, Math.floor(1.5 * k), Math.max(4, k / 2)];
  const params: Partial<TwoFluidParams> = { openSides: "y+", dtMax: Number(args.dtmax ?? 1e-3), cfl: Number(args.cfl ?? 1) };
  const sim = new TwoFluidSolver(device, pc, dims, h, params, 1 << 18);
  const { positions, velocities } = boxParticles([0, 0, 0], [a, a, dims[2] * h], h / 2);
  sim.spawn(positions, velocities);
  const n = sim.numParticles;
  const ts: number[] = [];
  const zs: number[] = [];
  const scale = Math.sqrt(G / a);
  const t0 = performance.now();
  while (sim.time * scale < 3.6) {
    sim.step(sim.chooseDt(), true);
    await sim.settle();
    const pos = new Float32Array(await sim.read(sim.positions, n * 16));
    const xs = new Float32Array(n);
    for (let i = 0; i < n; i++) xs[i] = pos[i * 4]!;
    xs.sort();
    ts.push(sim.time * scale);
    zs.push(xs[Math.floor(0.999 * (n - 1))]! / a);
  }
  const shift = 0.8 - interp(1.44, zs, ts);
  let maxRaw = 0;
  let ss = 0;
  let m = 0;
  for (const [Z, T] of MARTIN_MOYCE) {
    if (Z < 1.44) continue;
    const Ts = interp(Z, zs, ts);
    maxRaw = Math.max(maxRaw, Math.abs(Ts - T));
    ss += (Ts + shift - T) ** 2;
    m++;
  }
  const rms = Math.sqrt(ss / m);
  console.log(`  dam break k=${k}: ${sim.steps} steps, ${((performance.now() - t0) / 1000).toFixed(1)} s; T(Z=4.56) = ${interp(4.56, zs, ts).toFixed(2)} (measured 3.04)`);
  report(`dam break k=${k}: worst unaligned |dT|`, maxRaw, k < 16 || maxRaw < 0.1, k < 16 ? "(info)" : "(< 0.1; torch float32: 0.049)");
  report(`dam break k=${k}: aligned RMS`, rms, k < 16 || rms < 0.06, k < 16 ? "(info)" : "(< 0.06; torch float32: 0.046)");
  sim.destroy();
}

const run = (name: string) => !only || only.includes(name);
if (run("droplet")) {
  console.log("lone droplet (terminal slip, as test_lone_droplet_reaches_the_closure_terminal_slip)");
  await droplet(0.2, "paper");
  await droplet(1.0, "paper");
  await droplet(1.0, "schiller_naumann");
  await droplet(0.5, "paper", "x-x+y-y+z-z+");
}
if (run("pool")) {
  console.log("still pool");
  await pool();
}
if (run("dambreak")) {
  console.log("dam break vs Martin & Moyce (1952), square column");
  await dambreak(Number(args.k ?? 16));
}
console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
