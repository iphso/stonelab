// npm run bench:ab [-- --base=HEAD] [--kit-base=HEAD] [--cases=dambreak@48:1,glug:1]
//                    [--precision=0.01] [--min-samples=200] [--max-samples=1000]
//                    [--options=k:v,...] [--render] [--frame] [--base-options=k:v,...] [--gpu=auto]
//
// Did a change make Tide faster? -- answered on a GPU that other jobs keep busy. Absolute
// timings on a shared GPU swing several-fold with the other jobs' load, so comparing a run
// against a stored baseline, or two runs minutes apart, says nothing about a 10% change.
// This compares two versions of the code in ONE process instead, sample by sample:
//
//   base:    Tide at --base (default HEAD) on webgpu-compute-kit at --kit-base (default HEAD),
//            checked out as git worktrees under .ab/ (the kit there is built on demand);
//            --base=. uses the working trees themselves (to A/B --base-options vs --options).
//   current: the working trees as they are (the kit as last built: rebuild it first).
//
// Each case (scene[@cells per meter][:seconds]) is simulated to the same moment by both
// versions from the same seed, snapshotted, and then the same step is timed alternately --
// base, current, current, base, ... -- so each pair runs under the same load, and the
// reported speedup is the median of the per-pair ratios with a 95% bootstrap interval
// (webgpu-compute-kit's measureGpuPaired / pairedRatio). The interval is the honest part:
// when it straddles 1.000 the change is within what this run can resolve. Pairs are taken in
// rounds until the step's interval is within +-precision (default 1%): a few hundred pairs
// on a loaded GPU, a few seconds of GPU time per case.
//
// Resolution: A/A runs (identical code) on fully loaded GPUs land within 1.000 +- 2% -- the
// two versions get different GPU allocations, worth ~1-2% -- so changes under 2% are
// reported as "same" whatever their interval. Section rows are for finding where time went;
// kernels of a few microseconds shift by a few us with their neighbours.
//
// --render also times a frame's rendering (1280x720, after one step), paired the same way.
// --frame also times a live 4-step frame (advanceFrame): CPU encode+submit time, and wall time
// to GPU completion -- what per-step timestamps miss (JS encoding, submits, gaps between them).
//
// It also reports whether the two versions' physics agree at that moment: "bit-identical"
// particles, or the RMS position drift in cells (a pure refactor should be identical;
// anything that reorders float math drifts by rounding -- see npm run sparse:check).

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { formatPairedRatio, measureGpuPaired, pairedRatio, summarize } from "webgpu-compute-kit";
import type { SceneKey } from "@stonelab/physics/liquid/scene";
import { SUN_SECTIONS } from "@stonelab/render/liquid/sunlight";
import * as currentRenderer from "@stonelab/render/liquid/renderer";
import * as currentSetup from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const TIDE = resolve(dirname(fileURLToPath(import.meta.url)), "..");
/** Tide lives at packages/liquid in the Crucible monorepo; the kit is Crucible's sibling. */
const REPO = resolve(TIDE, "../..");
const KIT = resolve(REPO, "../webgpu-compute-kit");
const AB = join(TIDE, ".ab");

const args = parseArgs();
const ROUND = 50;
const minSamples = Number(args["min-samples"] ?? 200);
const maxSamples = Number(args["max-samples"] ?? 1000);
const precision = Number(args.precision ?? 0.01);
/** A section has to change by 2 us too: tiny kernels' timestamps are coarse. */
const RATIO = { absoluteTolerance: 0.002 };
const cases = (typeof args.cases === "string" ? args.cases : "dambreak@48:1,glug:1,pool:1,dambreak@80:1").split(",").map((spec) => {
  const m = /^(\w+)(?:@(\d+))?(?::([\d.]+))?$/.exec(spec);
  if (!m) throw new Error(`Bad case "${spec}" (want scene[@res][:seconds]).`);
  return { scene: m[1] as SceneKey, res: m[2] ? Number(m[2]) : undefined, seconds: m[3] ? Number(m[3]) : 1 };
});
const parseOptions = (s: unknown): Record<string, unknown> =>
  Object.fromEntries(
    (typeof s === "string" ? s.split(",") : []).map((kv) => {
      const [k, v] = kv.split(":");
      return [k!, v === "true" ? true : v === "false" ? false : Number.isNaN(Number(v)) ? v : Number(v)];
    }),
  );

const git = (dir: string, ...a: string[]) => execFileSync("git", ["-C", dir, ...a], { encoding: "utf8" }).trim();

/** A detached worktree of `repo` at `ref` under .ab/, returning its path and commit. */
function worktree(repo: string, name: string, ref: string): { dir: string; sha: string } {
  const sha = git(repo, "rev-parse", "--verify", `${ref}^{commit}`);
  const dir = join(AB, name);
  if (!existsSync(dir)) {
    mkdirSync(AB, { recursive: true });
    git(repo, "worktree", "add", "--detach", dir, sha);
  } else if (git(dir, "rev-parse", "HEAD") !== sha) {
    git(dir, "checkout", "--detach", "--force", sha);
  }
  return { dir, sha };
}

/** node_modules for a worktree: links to the real tree's packages, except `overrides`. */
function linkNodeModules(dir: string, from: string, overrides: Record<string, string> = {}): void {
  const nm = join(dir, "node_modules");
  mkdirSync(nm, { recursive: true });
  for (const entry of readdirSync(join(from, "node_modules"))) {
    const link = join(nm, entry);
    if (!existsSync(link)) symlinkSync(overrides[entry] ?? join(from, "node_modules", entry), link);
  }
}

/** Newest modification time under `dir` (ms). */
function newest(dir: string): number {
  let t = 0;
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    t = Math.max(t, e.isDirectory() ? newest(p) : statSync(p).mtimeMs);
  }
  return t;
}

type Setup = typeof currentSetup;
type Renderer = typeof currentRenderer;
let baseSetup: Setup = currentSetup;
let baseRenderer: Renderer = currentRenderer;
if (args.base !== ".") {
  const kit = worktree(KIT, "webgpu-compute-kit", typeof args["kit-base"] === "string" ? args["kit-base"] : "HEAD");
  linkNodeModules(kit.dir, KIT);
  const stamp = join(kit.dir, "dist", ".ab-built");
  if (!existsSync(stamp) || readFileSync(stamp, "utf8") !== kit.sha) {
    console.log(`Building webgpu-compute-kit ${kit.sha.slice(0, 7)} in .ab/ ...`);
    execFileSync("npm", ["run", "build"], { cwd: kit.dir, stdio: ["ignore", "ignore", "inherit"] });
    writeFileSync(stamp, kit.sha);
  }
  const repo = worktree(REPO, "Crucible", typeof args.base === "string" ? args.base : "HEAD");
  // workspaces hoist node_modules to the repo root, so the worktree's root gets the links
  linkNodeModules(repo.dir, REPO, { "webgpu-compute-kit": kit.dir });
  const tide = { dir: join(repo.dir, "packages/liquid"), sha: repo.sha };
  baseSetup = (await import(pathToFileURL(join(tide.dir, "src/setup.ts")).href)) as Setup;
  baseRenderer = (await import(pathToFileURL(join(tide.dir, "src/renderer.ts")).href)) as Renderer;
  const dirty = (repo: string) => (git(repo, "status", "--porcelain", "--untracked-files=no") ? " + uncommitted changes" : "");
  const baseLabel = `Tide ${tide.sha.slice(0, 7)} / kit ${kit.sha.slice(0, 7)}`;
  console.log(`base:    ${baseLabel}`);
  console.log(`current: Tide ${git(TIDE, "rev-parse", "--short", "HEAD")}${dirty(TIDE)} / kit ${git(KIT, "rev-parse", "--short", "HEAD")}${dirty(KIT)}`);
}
if (newest(join(KIT, "src")) > statSync(join(KIT, "dist", "index.js")).mtimeMs) {
  console.warn("WARNING: webgpu-compute-kit/src is newer than its dist/ -- run `npm run build` there, or this measures the old kit.");
}
const baseOptions = parseOptions(args["base-options"]);
const currentOptions = parseOptions(args.options);
if (Object.keys(baseOptions).length || Object.keys(currentOptions).length) {
  console.log(`options: base ${JSON.stringify(baseOptions)}, current ${JSON.stringify(currentOptions)}`);
}

const device = await nodeDevice();
const render = args.render === true;
const RENDER_SIZE: [number, number] = [1280, 720];
const RENDER_SECTIONS = ["splat shapes", "splat", "smooth + resolve", ...SUN_SECTIONS, "raymarch"];
const target = device.createTexture({ size: RENDER_SIZE, format: "bgra8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
const offscreen = { getCurrentTexture: () => target };
console.log(`ratio = current / base GPU time (< 1 is faster), [95% interval]; sampling until the step's is within +-${(precision * 100).toFixed(1)}%\n`);

for (const c of cases) {
  const sides = [
    { setup: baseSetup, renderer: baseRenderer, options: baseOptions },
    { setup: currentSetup, renderer: currentRenderer, options: currentOptions },
  ].map(({ setup, renderer, options }) => {
    const { solver } = setup.createSimulation(device, c.scene, { res: c.res, seed: setup.BENCH_SEED, ...options });
    return { setup, solver, renderer: render ? new renderer.LiquidRenderer(device, "bgra8unorm", solver, solver.scene.glass) : null };
  });
  // (Renderers from before async pipeline compilation have no `ready`.)
  for (const s of sides) await (s.renderer as { ready?: Promise<void> } | null)?.ready;
  for (const s of sides) await s.setup.advanceTo(device, s.solver, c.seconds);
  const [a, b] = await Promise.all(sides.map((s) => s.solver.readDiagnostics()));
  const g = sides[1]!.solver.grid;

  // Physics: do both versions agree at this moment?
  let physics: string;
  if (sides[0]!.solver.numParticles !== sides[1]!.solver.numParticles) {
    physics = `particle counts differ (${sides[0]!.solver.numParticles} vs ${sides[1]!.solver.numParticles})`;
  } else {
    let sq = 0;
    let identical = true;
    for (let i = 0; i < a!.positions.length; i++) {
      if (i % 4 === 3) continue;
      const d = a!.positions[i]! - b!.positions[i]!;
      if (d !== 0 || Number.isNaN(d)) identical = false;
      sq += d * d;
    }
    physics = identical ? "bit-identical" : `RMS drift ${(Math.sqrt(sq / sides[1]!.solver.numParticles) / g.dx).toFixed(3)} cells`;
  }

  const snaps = sides.map((s) => s.solver.snapshot());
  const dts = sides.map((s) => s.solver.lastDt);
  // Rounds of ROUND pairs of whole-step samples (then as many with per-section timestamps),
  // until the step's interval is within --precision or --max-samples is reached.
  const stepA: Record<string, number[]> = {}, stepB: Record<string, number[]> = {};
  const renderA: Record<string, number[]> = {}, renderB: Record<string, number[]> = {};
  const camera = currentSetup.defaultCamera(currentSetup.domainOf(sides[1]!.solver));
  const secA: Record<string, number[]> = {}, secB: Record<string, number[]> = {};
  const append = (into: Record<string, number[]>, from: Record<string, number[]>) => {
    for (const [l, xs] of Object.entries(from)) (into[l] ??= []).push(...xs);
  };
  let step = pairedRatio([], []);
  for (let round = 0; round * ROUND < maxSamples; round++) {
    const run = (timing: "sections" | { total: string }) =>
      measureGpuPaired(device, {
        samples: ROUND,
        warmupMs: round === 0 ? 1000 : 100,
        variants: sides.map((s, i) => (p) => (s.solver.restore(snaps[i]!), s.solver.step(dts[i]!, p, timing))),
      });
    const [a1, b1] = await run({ total: "step" });
    const [a2, b2] = await run("sections");
    [[stepA, a1], [stepB, b1], [secA, a2], [secB, b2]].forEach(([into, from]) => append(into!, from!));
    if (render) {
      // One step (untimed) then a frame, as the app draws after stepping.
      const [a3, b3] = await measureGpuPaired(device, {
        samples: ROUND,
        warmupMs: round === 0 ? 500 : 100,
        derived: { render: RENDER_SECTIONS },
        variants: sides.map((s, i) => (p) => {
          s.solver.restore(snaps[i]!);
          s.solver.step(dts[i]!);
          s.renderer!.render(offscreen, camera, RENDER_SIZE[0] / RENDER_SIZE[1], undefined, p);
        }),
      });
      append(renderA, a3!);
      append(renderB, b3!);
    }
    step = pairedRatio(stepA.step!, stepB.step!, RATIO);
    if ((round + 1) * ROUND >= minSamples && (step.hi - step.lo) / 2 <= precision * step.ratio) break;
  }
  // --frame: live frames of FRAME_STEPS steps (advanceFrame), paced like the app (at most
  // FRAMES_IN_FLIGHT submitted and unfinished, so encoding overlaps the GPU's previous frame).
  // A sample is RUN frames from the snapshot: the CPU time spent in advanceFrame per frame, and
  // the wall time per frame (throughput) -- what per-step timestamps can't see.
  const frameA: Record<string, number[]> = { cpu: [], wall: [] }, frameB: Record<string, number[]> = { cpu: [], wall: [] };
  if (args.frame === true) {
    const FRAME_STEPS = 4;
    const FRAMES_IN_FLIGHT = 2;
    const RUN = 12;
    const WARMUP = 4;
    for (let i = 0; i < Math.max(Math.round(minSamples / 4), 40) + WARMUP; i++) {
      // Alternate which side goes first: A B, B A, ...
      for (const k of i % 2 === 0 ? [0, 1] : [1, 0]) {
        const s = sides[k]!;
        s.solver.restore(snaps[k]!);
        await device.queue.onSubmittedWorkDone();
        let inFlight: Promise<void>[] = [];
        let cpu = 0;
        const t0 = performance.now();
        for (let f = 0; f < RUN; f++) {
          if (inFlight.length >= FRAMES_IN_FLIGHT) await inFlight.shift();
          const c0 = performance.now();
          s.solver.advanceFrame(FRAME_STEPS * dts[k]!, FRAME_STEPS);
          cpu += performance.now() - c0;
          inFlight.push(device.queue.onSubmittedWorkDone());
        }
        await Promise.all(inFlight);
        const wall = performance.now() - t0;
        inFlight = [];
        if (i < WARMUP) continue;
        const into = k === 0 ? frameA : frameB;
        into.cpu!.push(cpu / RUN);
        into.wall!.push(wall / RUN);
      }
    }
  }
  if (typeof args.dump === "string") writeFileSync(`${args.dump}-${c.scene}${c.res ?? ""}.json`, JSON.stringify({ stepA, stepB, secA, secB }));

  console.log(
    `${c.scene}${c.res ? `@${c.res}` : ""} at ${c.seconds} s: ${g.numCells.toLocaleString()} cells, ${sides[1]!.solver.numParticles.toLocaleString()} particles; ` +
      `physics ${physics}${dts[0] !== dts[1] ? `; dt differs (${dts[0]!.toExponential(3)} vs ${dts[1]!.toExponential(3)})` : ""}; ` +
        `pressure iterations used/encoded ${sides.map((s) => `${s.solver.pressureIterationsUsed}/${s.solver.pressureBudget}`).join(" vs ")}`,
  );
  const row = (label: string, base: number[], current: number[]) => {
    const r = pairedRatio(base, current, RATIO);
    const ms = (xs: number[]) => summarize(xs).median.toFixed(3).padStart(7);
    console.log(`  ${label.padEnd(22)} ${ms(base)} -> ${ms(current)} ms   ${formatPairedRatio(r)}`);
  };
  row(`step (${step.n} pairs)`, stepA.step!, stepB.step!);
  const labels = Object.keys(secB).filter((l) => secA[l]);
  for (const l of labels.sort((x, y) => summarize(secB[y]!).median - summarize(secB[x]!).median)) row(`  ${l}`, secA[l]!, secB[l]!);
  const only = [...Object.keys(secA).filter((l) => !secB[l]).map((l) => `${l} (base only)`), ...Object.keys(secB).filter((l) => !secA[l]).map((l) => `${l} (current only)`)];
  if (only.length) console.log(`  unmatched sections: ${only.join(", ")}`);
  if (frameA.cpu!.length) {
    row(`frame CPU encode`, frameA.cpu!, frameB.cpu!);
    row(`frame wall`, frameA.wall!, frameB.wall!);
  }
  if (render) {
    row(`render (${RENDER_SIZE.join("x")})`, renderA.render!, renderB.render!);
    for (const l of RENDER_SECTIONS) {
      if (renderA[l] && renderB[l]) row(`  ${l}`, renderA[l]!, renderB[l]!);
      else if (renderA[l] || renderB[l]) {
        const xs = (renderA[l] ?? renderB[l])!;
        console.log(`  ${`  ${l}`.padEnd(22)} ${summarize(xs).median.toFixed(3).padStart(7)} ms (${renderA[l] ? "base" : "current"} only)`);
      }
    }
  }
  console.log();

  for (const s of snaps) for (const buf of s.buffers) buf.destroy();
  for (const s of sides) {
    s.renderer?.destroy();
    s.solver.destroy();
  }
}
console.log(`(ms columns: medians under whatever load the GPU had -- compare ratios, not ms, across runs.)`);
device.destroy();
process.exit(0);
