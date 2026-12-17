/**
 * Tide's benchmark page (bench.html), run by `npm run bench` (scripts/bench.mjs) or opened
 * by hand. For each scenario:
 *
 * 1. Build the scene exactly as the app does (setup.ts), with a fixed seed, and run it
 *    `warmSeconds` into the flow, so the timings are of a representative, non-trivial state.
 * 2. Snapshot the full solver state. Every timed sample restores it and runs the *same*
 *    step with the same dt, so samples differ only by GPU noise, not by what the water is
 *    doing.
 * 3. Time: the whole step as the app encodes it (`step`), a per-stage breakdown (each stage
 *    in its own pass, so the stages sum to a little more than `step`), and rendering to a
 *    fixed-size offscreen target from the default camera.
 * 4. Restore and keep simulating to `checkSeconds`, then take a particle census: the
 *    physics checks that keep optimizations honest.
 *
 * Timing runs in interleaved rounds (every scenario, then every scenario again...) and
 * pools the samples: other work on the same GPU comes in bursts, and interleaving spreads
 * a burst across all scenarios instead of landing on whichever one was running.
 *
 * Publishes `window.__benchResult` (see BenchResult). URL params: `?only=glug,pool`,
 * `?samples=30` (per metric, split across the rounds), `?rounds=5`.
 */
import { measureGpuSamples, requestComputeDevice, summarize, type SampleStats } from "webgpu-compute-kit";
import { particleCensus, type Census } from "@stonelab/physics/liquid/census";
import { judge, SCENARIOS, type Check, type Scenario } from "@stonelab/physics/liquid/physics-checks";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { advanceTo, BENCH_SEED, createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import type { FlipSolver } from "@stonelab/physics/liquid/solver";

const FRAME_TIME = 1 / 60;
const RENDER_SIZE: [number, number] = [1280, 720];

export interface ScenarioResult {
  grid: [number, number, number];
  particles: number;
  dt: number;
  stepsPerFrame: number;
  timings: Record<string, SampleStats>;
  census: Census;
  checks: Check[];
}

export interface BenchResult {
  adapter: { vendor: string; architecture: string; description: string };
  userAgent: string;
  samples: number;
  rounds: number;
  scenarios: Record<string, ScenarioResult>;
}

const log = (message: string) => {
  console.log(`[bench] ${message}`);
  const el = document.getElementById("log");
  if (el) el.textContent += message + "\n";
};


interface Prepared {
  scenario: Scenario;
  sim: ReturnType<typeof createSimulation>;
  renderer: LiquidRenderer;
  target: GPUTexture;
  snap: ReturnType<FlipSolver["snapshot"]>;
  dt: number;
  samples: Map<string, number[]>;
}

async function prepare(device: GPUDevice, scenario: Scenario): Promise<Prepared> {
  const sim = createSimulation(device, scenario.scene, { seed: BENCH_SEED, ...scenario.options });
  const format = navigator.gpu.getPreferredCanvasFormat();
  const renderer = new LiquidRenderer(device, format, sim.solver, sim.scene.glass);
  await renderer.ready;
  const target = device.createTexture({ size: RENDER_SIZE, format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  log(`${scenario.name}: simulating to t = ${scenario.warmSeconds} s`);
  await advanceTo(device, sim.solver, scenario.warmSeconds);
  return { scenario, sim, renderer, target, snap: sim.solver.snapshot(), dt: sim.solver.lastDt, samples: new Map() };
}

/** One round of every timing for one scenario, appended to its sample pool. */
async function timeRound(device: GPUDevice, p: Prepared, samples: number): Promise<void> {
  const { solver } = p.sim;
  const offscreen = { getCurrentTexture: () => p.target };
  const camera = defaultCamera(domainOf(solver));
  const aspect = RENDER_SIZE[0] / RENDER_SIZE[1];
  const add = (prefix: string, raw: Record<string, number[]>) => {
    for (const [label, values] of Object.entries(raw)) {
      const name = prefix + label;
      p.samples.set(name, [...(p.samples.get(name) ?? []), ...values]);
    }
  };
  add("", await measureGpuSamples(device, { samples, sample: (prof) => (solver.restore(p.snap), solver.step(p.dt, prof, { total: "step" })) }));
  add("step:", await measureGpuSamples(device, { samples, sample: (prof) => (solver.restore(p.snap), solver.step(p.dt, prof, "sections")) }));
  const render = await measureGpuSamples(device, {
    samples,
    derived: { render: ["splat", "smooth + resolve", "raymarch"] },
    sample: (prof) => {
      solver.restore(p.snap);
      solver.step(p.dt);
      p.renderer.render(offscreen, camera, aspect, undefined, prof);
    },
  });
  add("", { render: render.render! });
  delete render.render;
  add("render:", render);
}

async function finish(device: GPUDevice, p: Prepared): Promise<ScenarioResult> {
  const { scene, solver } = p.sim;
  log(`${p.scenario.name}: physics to t = ${p.scenario.checkSeconds} s`);
  solver.restore(p.snap);
  await advanceTo(device, solver, p.scenario.checkSeconds);
  const d = await solver.readDiagnostics();
  const census = particleCensus(scene, solver.grid, d.positions, d.velocities, solver.numParticles, p.scenario.splitY);
  const checks = judge(p.scenario, census);
  for (const b of p.snap.buffers) b.destroy();
  p.target.destroy();
  const g = solver.grid;
  return {
    grid: [g.nx, g.ny, g.nz],
    particles: solver.numParticles,
    dt: p.dt,
    stepsPerFrame: Math.ceil(FRAME_TIME / p.dt - 1e-6),
    timings: Object.fromEntries([...p.samples].map(([name, values]) => [name, summarize(values)])),
    census,
    checks,
  };
}

async function main(): Promise<void> {
  const query = new URLSearchParams(location.search);
  const only = query.get("only")?.split(",");
  const samples = Math.max(3, Number(query.get("samples") ?? 30) || 30);
  const rounds = Math.max(1, Math.min(samples, Number(query.get("rounds") ?? 5) || 5));
  const { device, adapter, supportsTimestampQuery } = await requestComputeDevice({
    optionalFeatures: ["texture-formats-tier1"],
    onUncapturedError: (error) => {
      (window as unknown as Record<string, unknown>).__benchFatal = `WebGPU error: ${error.message}`;
    },
  });
  if (!supportsTimestampQuery) throw new Error("this GPU/browser has no timestamp-query support");
  const result: BenchResult = {
    adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture, description: adapter.info.description },
    userAgent: navigator.userAgent,
    samples,
    rounds,
    scenarios: {},
  };
  const prepared: Prepared[] = [];
  for (const scenario of SCENARIOS) if (!only || only.includes(scenario.name)) prepared.push(await prepare(device, scenario));
  for (let round = 0; round < rounds; round++) {
    log(`timing round ${round + 1}/${rounds}`);
    for (const p of prepared) await timeRound(device, p, Math.ceil(samples / rounds));
  }
  for (const p of prepared) {
    const r = (result.scenarios[p.scenario.name] = await finish(device, p));
    log(`${p.scenario.name}: step ${r.timings.step!.median.toFixed(3)} ms, render ${r.timings.render!.median.toFixed(3)} ms`);
  }
  (window as unknown as Record<string, unknown>).__benchResult = result;
  log("done");
}

main().catch((err) => {
  (window as unknown as Record<string, unknown>).__benchFatal = (err as Error).stack ?? String(err);
  log(`FAILED: ${(err as Error).message}`);
});
