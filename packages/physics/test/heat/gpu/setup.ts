import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";

await selectNvidiaGpu("auto");
await installNodeWebGpu();
