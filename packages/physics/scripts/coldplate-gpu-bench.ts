// GPU conduction timing on the skived section at growing scale: f32 PCG solve and the full
// f64-refined solve. Run: npx vite-node scripts/coldplate-gpu-bench.ts -- 1 2 4
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { assembleConduction, auditEnergy, relativeRhs } from "../src/coldplate/conduction.js";
import { GpuConduction } from "../src/coldplate/gpuConduction.js";
import { skivedSection } from "../test/coldplate/fixtures.js";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] });
for (const scale of process.argv.slice(2).filter((a) => a !== "--").map(Number)) {
  let t = performance.now();
  const op = assembleConduction(skivedSection({ scale }));
  const tAsm = performance.now() - t;
  t = performance.now();
  const gpu = new GpuConduction(device, op);
  const tSetup = performance.now() - t;
  const b = relativeRhs(op, 300);
  const rhs = Float32Array.from(b);
  await gpu.solveF32(rhs); // warm-up (pipelines)
  t = performance.now();
  const one = await gpu.solveF32(rhs, 1e-5);
  const tOne = performance.now() - t;
  const theta = new Float64Array(op.grid.n);
  const st = await gpu.solve(b, theta, { tol: 2e-11 });
  const a = auditEnergy(op, theta, 300);
  console.log(`scale ${scale}: ${op.grid.nx}x${op.grid.ny}x${op.grid.nz} = ${(op.grid.n / 1e6).toFixed(2)}M cells, ${gpu.levels.length} levels; ` +
    `assemble ${tAsm.toFixed(0)} ms, hierarchy+upload ${tSetup.toFixed(0)} ms; f32 solve to 1e-5: ${one.iterations} its ${tOne.toFixed(0)} ms ` +
    `(${(tOne / one.iterations).toFixed(1)} ms/it); refined to 2e-11: passes ${st.inner.join(",")} in ${st.ms.toFixed(0)} ms, closure ${a.closure.toExponential(1)}`);
}
process.exit(0);
