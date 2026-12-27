// Rung 14: Boutin et al. 2016 flow distribution. Usage: npx vite-node run_boutin.ts <lpm> <pitch mm> <scale>
//   env SCHEME=vanleer (default) | linearUpwind | central
import { readFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { boutinCase, channelFractions } from "../../../packages/physics/src/coldplate/cases/boutin2016";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";
await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const [lpm, pitchMm, scale] = [Number(process.argv[2] ?? 0.18), Number(process.argv[3] ?? 6), Number(process.argv[4] ?? 1)];
const p = boutinCase({ lpm, pitch: pitchMm * 1e-3, scale });
const t0 = performance.now();
const scheme = (process.env.SCHEME ?? "linearUpwind") as "vanleer" | "linearUpwind" | "central";
const gs = new GpuSimplec(device, new FlowSolver(p), { scheme });
const r = await gs.solve({ tol: 1e-6, maxOuter: 20000, log: process.env.LOG ? console.log : undefined });
const sig = channelFractions(p, gs.cpu.vel[0]!);
const data = JSON.parse(readFileSync(new URL("./fig6a.json", import.meta.url), "utf8")) as { piv: number[]; authors_cfd: number[] };
let inl = 0, A = 0;
const g = p.grid;
for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(0, j, k); if (p.fluid[c]) { inl += gs.cpu.p[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
console.log(`Boutin ${scheme} ${lpm} L/min pitch ${pitchMm} mm scale ${scale}: ${g.nx}x${g.ny}x${g.nz} = ${g.n} cells (${p.fluid.reduce((a, b) => a + b, 0)} fluid); outer ${r.outer} conv ${r.converged} floor ${r.floor}; mass after projection ${r.projection![1].toExponential(1)}; ${((performance.now() - t0) / 1e3).toFixed(1)} s; inlet p ${(inl / A).toFixed(2)} Pa`);
console.log(`sigma  ${sig.map((v) => v.toFixed(3)).join(" ")}`);
if (lpm === 0.18) {
  console.log(`PIV    ${data.piv.map((v) => v.toFixed(3)).join(" ")}`);
  console.log(`E      ${sig.map((v, i) => (v - data.piv[i]!).toFixed(3)).join(" ")}`);
  console.log(`E/PIV  ${sig.map((v, i) => ((v / data.piv[i]! - 1) * 100).toFixed(0) + "%").join(" ")}`);
  console.log(`vs authors' CFD: ${sig.map((v, i) => (v - data.authors_cfd[i]!).toFixed(3)).join(" ")}`);
}
process.exit(0);
