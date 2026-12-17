// npm run physics [-- --only=glug,pool] [--gpu=auto] [--model=unifluids|mixture]
//
// The physics checks of npm run bench (src/physics-checks.ts), in Node on Dawn: each scenario
// simulated from its fixed seed to checkSeconds, then a particle census against its bounds.
// No browser and no timings -- for checking a solver change quickly. Exit status 1 when a
// check fails.
import { particleCensus } from "@stonelab/physics/liquid/census";
import { judge, SCENARIOS } from "@stonelab/physics/liquid/physics-checks";
import { advanceTo, BENCH_SEED, createSimulation } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const only = typeof args.only === "string" ? args.only.split(",") : null;
const device = await nodeDevice();
let failed = 0;
for (const scenario of SCENARIOS) {
  if (only && !only.includes(scenario.name)) continue;
  const { scene, solver } = createSimulation(device, scenario.scene, {
    seed: BENCH_SEED,
    ...scenario.options,
    ...(typeof args.model === "string" ? { twoPhaseModel: args.model as "unifluids" | "mixture" } : {}),
  });
  await advanceTo(device, solver, scenario.checkSeconds);
  const d = await solver.readDiagnostics();
  const census = particleCensus(scene, solver.grid, d.positions, d.velocities, solver.numParticles, scenario.splitY);
  console.log(`${scenario.name} at t = ${scenario.checkSeconds} s (${solver.numParticles} particles)`);
  for (const c of judge(scenario, census)) {
    const bounds = [c.min !== undefined ? `>= ${c.min}` : "", c.max !== undefined ? `<= ${c.max}` : ""].filter(Boolean).join(", ");
    console.log(`  ${c.ok ? "ok  " : "FAIL"} ${c.name}: ${+c.value.toPrecision(4)}${bounds ? ` (${bounds})` : ""}`);
    if (!c.ok) failed++;
  }
  solver.destroy();
}
process.exit(failed > 0 ? 1 : 0);
