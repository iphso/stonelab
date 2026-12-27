// Isothermal flow solve of one Qu & Mudawar case on the GPU, residual history (scheme study).
// Usage: SCHEME=linearUpwind|vanleer npx vite-node flow_only.ts <Re> [scale]
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
import { quMudawarCase } from "../../../packages/physics/src/coldplate/cases/quMudawar2002";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const Re = Number(process.argv[2] ?? 1454), scale = Number(process.argv[3] ?? 1);
const p = quMudawarCase({ Re, qEff: 100, slotTop: 2e-3, scale });
const g = p.grid;
const fluid = Uint8Array.from(p.mat, (m) => (m === p.fluidMaterial ? 1 : 0));
const muF = p.coolant.mu;
const mu = new Float64Array(g.n).fill(typeof muF === "number" ? muF : muF(p.Tin));
const flow = new FlowSolver({ grid: g, fluid, rho: p.coolant.rho, mu, boundaries: p.flowBoundaries, wallDist: p.wallDist });
const scheme = (process.env.SCHEME ?? "linearUpwind") as "vanleer" | "linearUpwind" | "central";
const gs = new GpuSimplec(device, flow, { scheme, alphaU: Number(process.env.ALPHA ?? 0.8) });
const t0 = performance.now();
const r = await gs.solve({ tol: 1e-6, maxOuter: Number(process.env.ITERS ?? 6000), stall: 1e9, log: (s) => console.log(s) });
console.log(`${scheme} Re ${Re}: outer ${r.outer} converged ${r.converged} ${((performance.now() - t0) / 1e3).toFixed(0)} s`);
process.exit(0);
