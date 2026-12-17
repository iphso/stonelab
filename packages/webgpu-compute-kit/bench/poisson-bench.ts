// npm run bench:poisson [-- --update] [--samples=30] [--rounds=5]
// npm run bench:poisson -- --compare=tailCells:0,256,4096
//
// GridPoissonSolver on its own, in Node on the GPU (no browser, no render loop): GPU time per
// solve, dispatches per solve, and the true residual it buys, on synthetic problems sized like
// Tide's pressure solves.
//
// Every problem x solver variant is measured in interleaved rounds within this one process,
// so GPU clock ramps and other load hit all of them alike (separate processes on the same
// card disagreed by up to 2x).
//
// Default mode compares with bench/poisson-baseline.json and exits 1 if a solve got slower
// beyond noise or its residual more than 2x worse. --compare=<option>:<v1>,<v2>,... instead
// runs each value of one GridPoissonSolver option side by side (A/B tuning).
//
// --gpu=auto (default: the least busy) or --gpu=0/1 picks the GPU; an explicit
// MESA_VK_DEVICE_SELECT overrides "auto" (see node-gpu.mjs).

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { describeNvidiaGpu, installNodeWebGpu, selectNvidiaGpu } from "./node-gpu.mjs";
import { requestComputeDevice } from "../src/device.js";
import { PoissonBenchCase } from "../src/poisson-bench.js";
import type { GridPoissonOptions } from "../src/poisson.js";
import { randomRhs, syntheticProblem, type Dims } from "../src/poisson-reference.js";
import { compareToBaseline, formatComparison, type SampleStats } from "../src/bench-stats.js";

const args: Record<string, string | true> = Object.fromEntries(
  process.argv.slice(2).map((a) => {
    const [k, ...v] = a.replace(/^--/, "").split("=");
    return [k!, v.length ? v.join("=") : true];
  }),
);
const baselinePath = new URL("./poisson-baseline.json", import.meta.url);
const samples = Number(args.samples ?? 30);
const rounds = Number(args.rounds ?? 5);

const PROBLEMS: { name: string; dims: Dims; airDensity?: number; slab?: boolean; open?: boolean; maxIterations: number }[] = [
  // Tide's dam break grid, free surface (open top).
  { name: "open-103x32x32", dims: [103, 32, 32], open: true, maxIterations: 20 },
  // Tide's glugging grid: sealed, slab with a hole, a bubble at the real 1:800 density ratio.
  { name: "sealed-40x80x40-1:800", dims: [40, 80, 40], slab: true, airDensity: 0.0012, maxIterations: 30 },
  // Tide's still pool grid.
  { name: "open-48x32x32", dims: [48, 32, 32], open: true, maxIterations: 20 },
];

// Variants: the defaults, or one option at several values.
let variants: { name: string; solver: Partial<GridPoissonOptions> }[] = [{ name: "", solver: {} }];
if (typeof args.compare === "string") {
  const [option, values] = args.compare.split(":");
  variants = values!.split(",").map((v) => ({ name: `${option}=${v}`, solver: { [option!]: v === "true" ? true : v === "false" ? false : Number.isNaN(Number(v)) ? v : Number(v) } }));
}

const { load } = await selectNvidiaGpu(args.gpu === undefined || args.gpu === "auto" ? "auto" : Number(args.gpu));
await installNodeWebGpu(process.env.DAWN_OPTIONS ? process.env.DAWN_OPTIONS.split(" ") : []);
const { device, adapter } = await requestComputeDevice({ onUncapturedError: (e) => console.error("WebGPU error:", e.message) });
const gpu = `${adapter.info.vendor} ${adapter.info.architecture}`.trim();
console.log(`GPU: ${gpu} (${adapter.info.description}), ${describeNvidiaGpu(load)}`);

const cases: { key: string; c: PoissonBenchCase }[] = [];
for (const p of PROBLEMS) {
  const level = syntheticProblem(p.dims, p);
  const problem = { name: p.name, dims: p.dims, beta: level.beta, flags: level.flags, rhs: randomRhs(level, 7), singular: !p.open };
  for (const v of variants) {
    cases.push({ key: v.name ? `${p.name} ${v.name}` : p.name, c: PoissonBenchCase.create(device, problem, { maxIterations: p.maxIterations, solver: v.solver }) });
  }
}

// Accuracy first (cheap), then timing in interleaved rounds.
const residuals = new Map<string, number>();
for (const { key, c } of cases) residuals.set(key, await c.residualAt());
if (variants.length === 1) {
  for (const { key, c } of cases) console.log(`${key} residual by iterations: ` + (await c.sweep()).map((s) => `${s.iterations}:${s.residual.toExponential(1)}`).join("  "));
}
for (let r = 0; r < rounds; r++) {
  for (const { c } of cases) await c.measure(Math.ceil(samples / rounds), r === 0 ? 1500 : 300);
}

console.log();
for (const { key, c } of cases) {
  const t = c.timing;
  console.log(
    `${key}: ${c.unknowns.toLocaleString()} unknowns, ${c.levels} levels, ${c.options.maxIterations} its, ${c.dispatches} dispatches -> ` +
      `${t.median.toFixed(3)} ms [p10 ${t.p10.toFixed(3)}, p90 ${t.p90.toFixed(3)}], residual ${residuals.get(key)!.toExponential(2)}`,
  );
}

let exitCode = 0;
if (variants.length === 1) {
  const timings: Record<string, SampleStats> = Object.fromEntries(cases.map(({ key, c }) => [key, c.timing]));
  const summary = Object.fromEntries(cases.map(({ key, c }) => [key, { dispatches: c.dispatches, residual: residuals.get(key) }]));
  const baseline = existsSync(baselinePath) ? JSON.parse(readFileSync(baselinePath, "utf8")) : null;
  console.log();
  if (args.update) {
    writeFileSync(baselinePath, JSON.stringify({ date: new Date().toISOString(), gpu, timings, summary }, null, 2) + "\n");
    console.log("Baseline written: bench/poisson-baseline.json");
  } else if (baseline) {
    const rows = compareToBaseline(timings, baseline.timings);
    console.log(formatComparison(rows));
    for (const { key, c } of cases) {
      const b = baseline.summary[key];
      if (!b) continue;
      const res = residuals.get(key)!;
      console.log(`${key}: dispatches ${b.dispatches} -> ${c.dispatches}, residual ${b.residual.toExponential(2)} -> ${res.toExponential(2)}${res > 2 * b.residual && res > 1e-6 ? "  RESIDUAL WORSE" : ""}`);
      if (res > 2 * b.residual && res > 1e-6) exitCode = 1;
    }
    if (baseline.gpu === gpu && rows.some((r) => r.status === "slower")) exitCode = 1;
  } else {
    console.log("No baseline yet: npm run bench:poisson -- --update");
  }
}
for (const { c } of cases) c.destroy();
device.destroy();
process.exit(exitCode);
