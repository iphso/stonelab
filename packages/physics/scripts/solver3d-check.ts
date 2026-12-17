// Compiles every Solver3D kernel and prints the compiler's messages (a quick WGSL check).
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { defineKernel, requestComputeDevice } from "webgpu-compute-kit";
import { resolveConfig } from "../src/solver3d/config.js";
import { sdfWgsl } from "../src/solver3d/geometry.js";
import * as PS from "../src/solver3d/poisson.js";
import { CFR_SPEC, divergenceSpec, momentumSpec, projectSpec, scalarSpec, statsSpec, waleSpec, zStatsSpec } from "../src/solver3d/kernels.js";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: () => {} });
const c = resolveConfig({ grid: { nx: 8, ny: 8, nz: 4, h: 0.3, hz: 0.3 }, geometry: { tube: { radius: 0.8 }, discs: [{ z: 0.5, radius: 0.3, thickness: 0.1 }] }, fluid: { nu: 1 }, time: { tEnd: 1 } });
const sdf = sdfWgsl(c);
let bad = 0;
for (const spec of [waleSpec(sdf), momentumSpec(sdf), scalarSpec(sdf), divergenceSpec(sdf), projectSpec(sdf), statsSpec(sdf), zStatsSpec(sdf), CFR_SPEC, ...PS.POISSON_KERNELS, ...PS.POISSON_KERNELS.map((k) => PS.maskVariant(k))]) {
  try {
    await defineKernel(device, spec as never).check();
    console.log(`ok   ${spec.label}`);
  } catch (e) {
    bad++;
    console.log(`FAIL ${spec.label}\n${(e as Error).message}`);
  }
}
process.exit(bad ? 1 : 0);
