import { installNodeWebGpu, selectNvidiaGpu } from "../../bench/node-gpu.mjs";

await selectNvidiaGpu("auto");
await installNodeWebGpu();
