// Cold-plate GPU tests run on a real GPU in Node (Dawn). Without one (no `webgpu` package, no
// adapter) they skip: hasGpu() is false.
import { installWebGpuConstants } from "webgpu-compute-kit/testing";

let ok = false;
try {
  const { installNodeWebGpu, selectNvidiaGpu } = await import("webgpu-compute-kit/node-gpu");
  await selectNvidiaGpu("auto", 2048);
  const gpu = await installNodeWebGpu();
  ok = (await gpu.requestAdapter()) !== null;
} catch {
  ok = false;
}
if (!ok) installWebGpuConstants();
(globalThis as { __solver3dGpu?: boolean }).__solver3dGpu = ok;
