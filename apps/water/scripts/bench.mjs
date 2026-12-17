#!/usr/bin/env node
// npm run bench [-- --update] [--only=glug,pool] [--samples=30] [--strict] [--force]
//
// Serves the app with Vite, runs bench.html in Chrome on the real GPU (webgpu-compute-kit's
// bench runner), then compares GPU times against bench/baseline.json and prints the
// physics checks.
//
// Exit status 1 when a physics check fails, or when a gated metric (each scenario's whole
// `step` and `render`) is slower than the baseline beyond its noise. Per-stage rows are
// shown for finding *where* time went, and only gate with --strict.
// --update writes the current run as the new baseline (commit it with the change that
// earned it).
//
// Chrome runs on GPU 0, which other jobs may share. When nvidia-smi shows it busy before the
// run, timings are neither gated nor (without --force) written as a baseline: they measure
// the other jobs as much as Tide. Compare code under load with npm run bench:ab instead.

import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { launchGpuBrowser, runBenchPage } from "webgpu-compute-kit/bench-runner";
import { compareToBaseline, formatComparison } from "webgpu-compute-kit/bench-stats";
import { nvidiaGpuLoad } from "webgpu-compute-kit/node-gpu";

const root = fileURLToPath(new URL("..", import.meta.url));
const baselinePath = `${root}bench/baseline.json`;
const lastRunPath = `${root}bench/last-run.json`;

const args = Object.fromEntries(
  process.argv.slice(2).map((a) => {
    const [k, ...v] = a.replace(/^--/, "").split("=");
    return [k, v.length ? v.join("=") : true];
  }),
);

// Chrome's GPU (see the note above); busy = other work kept it over 20% utilized.
const BUSY_PERCENT = 20;
const chromeGpu = (await nvidiaGpuLoad())?.[0];
const busy = chromeGpu !== undefined && chromeGpu.utilization > BUSY_PERCENT;
if (busy) console.log(`GPU 0 is ${Math.round(chromeGpu.utilization)}% busy with other work: timings will not be gated (npm run bench:ab compares code under load).`);

const server = await createServer({ root, logLevel: "warn", server: { port: 0, host: "127.0.0.1" } });
await server.listen();
const { port } = server.httpServer.address();
const base = `http://127.0.0.1:${port}`;

let exitCode = 0;
let browser;
try {
  const launched = await launchGpuBrowser({ probeUrl: `${base}/bench.html?probe` });
  browser = launched.browser;
  const adapterName = `${launched.adapter.vendor} ${launched.adapter.architecture} ${launched.adapter.description}`.trim();
  console.log(`GPU: ${adapterName}`);

  const query = new URLSearchParams();
  if (args.only) query.set("only", args.only);
  if (args.samples) query.set("samples", args.samples);
  if (args.rounds) query.set("rounds", args.rounds);
  const result = await runBenchPage(browser, `${base}/bench.html?${query}`, {
    onLog: (line) => {
      if (line.includes("[bench]") || line.includes("error")) console.log(line.replace(/^\[page \w+\] /, ""));
    },
  });

  // Flatten to "scenario/metric".
  const timings = {};
  for (const [name, s] of Object.entries(result.scenarios)) for (const [metric, stats] of Object.entries(s.timings)) timings[`${name}/${metric}`] = stats;
  mkdirSync(`${root}bench`, { recursive: true });
  writeFileSync(lastRunPath, JSON.stringify({ date: new Date().toISOString(), gpu: adapterName, ...result }, null, 2) + "\n");

  console.log();
  for (const [name, s] of Object.entries(result.scenarios)) {
    console.log(
      `${name}: ${s.grid.join("x")} grid, ${s.particles.toLocaleString()} particles, dt ${(s.dt * 1000).toFixed(2)} ms (${s.stepsPerFrame} step/frame)`,
    );
    for (const c of s.checks) {
      const bounds = [c.min !== undefined ? `>= ${c.min}` : "", c.max !== undefined ? `<= ${c.max}` : ""].filter(Boolean).join(", ");
      console.log(`  ${c.ok ? "ok  " : "FAIL"} ${c.name}: ${+c.value.toPrecision(4)}${bounds ? `  (${bounds})` : ""}`);
      if (!c.ok) exitCode = 1;
    }
  }

  const baseline = existsSync(baselinePath) ? JSON.parse(readFileSync(baselinePath, "utf8")) : null;
  console.log();
  if (args.update && busy && !args.force) {
    console.log("Not writing a baseline from a busy GPU (--force to anyway).");
  } else if (args.update) {
    const merged = { ...(baseline?.gpu === adapterName ? baseline.timings : {}), ...timings };
    writeFileSync(baselinePath, JSON.stringify({ date: new Date().toISOString(), gpu: adapterName, timings: merged }, null, 2) + "\n");
    console.log(`Baseline written: ${Object.keys(timings).length} metrics -> bench/baseline.json`);
  } else if (!baseline) {
    console.log("No baseline yet: run `npm run bench -- --update` to record one.");
  } else {
    // Only compare what this run measured (so --only doesn't report everything else missing).
    const scenarios = new Set(Object.keys(result.scenarios));
    const relevant = Object.fromEntries(Object.entries(baseline.timings).filter(([k]) => scenarios.has(k.split("/")[0])));
    const rows = compareToBaseline(timings, relevant);
    console.log(`GPU time vs baseline (${baseline.date.slice(0, 10)}), medians of ${result.samples} samples:`);
    console.log(formatComparison(rows));
    if (busy) {
      console.log("\nGPU busy with other work; not gating on timings.");
    } else if (baseline.gpu !== adapterName) {
      console.log(`\nBaseline was recorded on "${baseline.gpu}"; not gating on timings.`);
    } else {
      const gated = rows.filter((r) => r.status === "slower" && (args.strict || /\/(step|render)$/.test(r.name)));
      if (gated.length > 0) {
        console.log(`\nSlower than baseline: ${gated.map((r) => r.name).join(", ")}`);
        exitCode = 1;
      }
    }
  }
} catch (err) {
  console.error(err);
  exitCode = 1;
} finally {
  await browser?.close();
  await server.close();
}
process.exit(exitCode);
