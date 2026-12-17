// Per-kernel GPU timing of a Solver3D config: npx vite-node scripts/solver3d-profile.ts -- <config.json> [--gpu=1]
import { readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { Solver3D } from "../src/solver3d/solver.js";
import { initialScalars, initialVelocity } from "../src/solver3d/init.js";

const args = process.argv.slice(2).filter((a) => a !== "--");
const gpu = args.find((a) => a.startsWith("--gpu="))?.slice(6) ?? "auto";
const cfg = JSON.parse(readFileSync(args.find((a) => !a.startsWith("--"))!, "utf8"));
await selectNvidiaGpu(gpu === "auto" ? "auto" : Number(gpu), 4096);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => console.log(e.message) });
const s = new Solver3D(device, cfg);
await s.setState(initialVelocity(s.config, s.geom, s.mask), initialScalars(s.config, s.n));
s.advance(5);
const d = await s.diagnostics();
s.poisson.options.maxIter = Math.max(4, Math.ceil(1.5 * d.poissonIterations) + 2);
const prof = await s.profile();
const stage = Object.values(prof).reduce((a, b) => a + b, 0);
console.log(JSON.stringify({ cells: s.n, mcells: s.n / 1e6, poissonIters: d.poissonIterations, encodedIters: s.poisson.options.maxIter, msPerStage: prof, msPerStep: 3 * stage, msPerStepPerMcell: (3 * stage) / (s.n / 1e6), MiB: s.bytes / 2 ** 20 }, null, 1));
