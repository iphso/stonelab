// Shared by the offline (Node, Dawn) scripts.
import { deflateSync } from "node:zlib";
import { requestComputeDevice } from "webgpu-compute-kit";
import { logGpuMemory } from "@stonelab/render/cinema/node";
import { describeNvidiaGpu, installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";

export function parseArgs(argv = process.argv.slice(2)): Record<string, string | true> {
  return Object.fromEntries(
    argv.map((a) => {
      const [k, ...v] = a.replace(/^--/, "").split("=");
      return [k!, v.length ? v.join("=") : true];
    }),
  );
}

export async function nodeDevice(gpu = parseArgs().gpu): Promise<GPUDevice> {
  const { load } = await selectNvidiaGpu(gpu === undefined || gpu === true || gpu === "auto" ? "auto" : Number(gpu));
  await installNodeWebGpu();
  const { device, adapter } = await requestComputeDevice({
    optionalFeatures: ["timestamp-query"],
    requiredLimits: { maxStorageBufferBindingSize: 256 << 20, maxBufferSize: 256 << 20, maxStorageBuffersPerShaderStage: 10 },
    onUncapturedError: (e) => {
      console.error("WebGPU error:", e.message);
      process.exit(1);
    },
  });
  console.log(`GPU: ${adapter.info.vendor} ${adapter.info.architecture}, ${describeNvidiaGpu(load)}`);
  // (`--buffers`: what the run held on the GPU, listed at exit)
  if (parseArgs().buffers) logGpuMemory(device, adapter.limits.maxStorageBufferBindingSize);
  return device;
}

export async function readF32(device: GPUDevice, buffer: GPUBuffer): Promise<Float32Array> {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}
export function png(rgba: Uint8Array, w: number, h: number): Buffer {
  const crcTable = new Uint32Array(256).map((_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf: Buffer) => {
    let c = 0xffffffff;
    for (const b of buf) c = crcTable[(c ^ b) & 0xff]! ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
    const sum = Buffer.alloc(4);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([len, body, sum]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(w, 0);
  header.writeUInt32BE(h, 4);
  header.set([8, 6, 0, 0, 0], 8);
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) raw.set(rgba.subarray(y * w * 4, (y + 1) * w * 4), y * (w * 4 + 1) + 1);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", header), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
