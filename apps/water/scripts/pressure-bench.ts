// npm run bench:pressure [-- --samples=30] [--compare=tailCells:0,1024] [--set=sparse:true]
// npm run bench:pressure -- --scene=dambreak --res=64 --times=1   (one scene, at a chosen resolution)
//
// Tide's real pressure solves, offline: runs the actual simulation in Node on the GPU (Dawn,
// no browser, no rendering), captures the pressure problem at a few moments of each scene --
// right-hand side, coefficients, cell types and the warm start from the previous step --
// and solves each one in isolation with webgpu-compute-kit's PoissonBenchCase:
//   - residual by iteration count: how many iterations the real, warm-started solve needs;
//   - GPU time per solve at the scene's iteration count, measured in interleaved rounds.
//
// --gpu=auto/0/1 picks the GPU (see scripts/common.ts). On a GPU shared with other work the
// absolute times swing several-fold; compare code with npm run bench:ab instead.

import { PoissonBenchCase, type GridPoissonOptions } from "webgpu-compute-kit";
import type { SceneKey } from "@stonelab/physics/liquid/scene";
import { createSimulation, BENCH_SEED, advanceTo } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const samples = Number(args.samples ?? 30);
const rounds = Number(args.rounds ?? 5);

const CAPTURES: { scene: SceneKey; times: number[] }[] =
  typeof args.scene === "string"
    ? [{ scene: args.scene as SceneKey, times: (typeof args.times === "string" ? args.times : "1").split(",").map(Number) }]
    : [
        { scene: "dambreak", times: [0.5, 1.5] },
        { scene: "glug", times: [1, 2.5] },
        { scene: "pool", times: [1] },
      ];
const res = typeof args.res === "string" ? Number(args.res) : undefined;

const parseValue = (v: string) => (v === "true" ? true : v === "false" ? false : Number.isNaN(Number(v)) ? v : Number(v));
// --set=option:value,option:value applies to every variant.
const fixed: Partial<GridPoissonOptions> = Object.fromEntries(
  (typeof args.set === "string" ? args.set.split(",") : []).map((kv) => {
    const [k, v] = kv.split(":");
    return [k!, parseValue(v!)];
  }),
);
let variants: { name: string; solver: Partial<GridPoissonOptions> }[] = [{ name: "", solver: fixed }];
if (typeof args.compare === "string") {
  const [option, values] = args.compare.split(":");
  variants = values!.split(",").map((v) => ({ name: ` ${option}=${v}`, solver: { ...fixed, [option!]: parseValue(v) } }));
}

const device = await nodeDevice();

const cases: { key: string; c: PoissonBenchCase }[] = [];
for (const { scene: key, times } of CAPTURES) {
  const { scene, solver } = createSimulation(device, key, { seed: BENCH_SEED, res });
  for (const t of times) {
    await advanceTo(device, solver, t);
    const snap = solver.snapshot();
    const dt = solver.lastDt;
    const p = await solver.capturePressureProblem(dt);
    solver.restore(snap);
    for (const b of snap.buffers) b.destroy();
    const g = solver.grid;
    const name = `${key}${res ? `/${res}` : ""}@${t}s`;
    for (const v of variants) {
      cases.push({
        key: name + v.name,
        c: PoissonBenchCase.create(
          device,
          { name, dims: [g.nx, g.ny, g.nz], beta: p.beta, flags: p.flags, rhs: p.rhs, x0: p.x0, singular: scene.airDensity !== undefined },
          { maxIterations: solver.settings.pressureIterations, solver: v.solver },
        ),
      });
    }
  }
}

const residuals = new Map<string, number>();
for (const { key, c } of cases) residuals.set(key, await c.residualAt());
{
  console.log("\nTrue residual by iteration count (warm-started, as in the simulation):");
  for (const { key, c } of cases) {
    const sweep = await c.sweep([0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 30, 40]);
    console.log(`  ${key.padEnd(14)} ` + sweep.map((s) => `${s.iterations}:${s.residual.toExponential(1)}`).join(" "));
  }
}
for (let r = 0; r < rounds; r++) for (const { c } of cases) await c.measure(Math.ceil(samples / rounds), r === 0 ? 1500 : 300);

console.log();
for (const { key, c } of cases) {
  const t = c.timing;
  console.log(
    `${key}: ${c.unknowns.toLocaleString()} unknowns, ${c.options.maxIterations} its, ${c.dispatches} dispatches -> ` +
      `${t.median.toFixed(3)} ms [p10 ${t.p10.toFixed(3)}, p90 ${t.p90.toFixed(3)}], residual ${residuals.get(key)!.toExponential(2)}`,
  );
}
for (const { c } of cases) c.destroy();
device.destroy();
process.exit(0);
