// Checks the WGSL denoiser (@stonelab/render/pathtrace/denoise) against PyTorch on a test case from
// vtxshade/denoise/export.py --case: the same three frames in, the same two signals out.
//   npx vite-node scripts/denoise-check.ts -- --case=<dir> --weights=<denoise-weights.ts> [--gpu=0] [--time=4K]
import { readFileSync } from "node:fs";
import { FireDenoiser, type DenoiseWeights } from "@stonelab/render/pathtrace/denoise";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs(process.argv.slice(2));
const dir = String(args.case);
const { DENOISE_WEIGHTS } = (await import(String(args.weights))) as { DENOISE_WEIGHTS: DenoiseWeights };
const device = await nodeDevice();
const errs = await FireDenoiser.checkShaders(device, DENOISE_WEIGHTS.widths);
if (errs.length) throw new Error(errs.join("\n"));
const c = JSON.parse(readFileSync(`${dir}/case.json`, "utf8")) as { width: number; height: number; crop: [number, number]; spp: number; cameras: { tag: string; viewProj: number[]; eye: number[]; simTime: number }[] };
const { width: W, height: H } = c;
const [w, h] = c.crop;
const upload = (tag: string) => {
  const data = readFileSync(`${dir}/${tag}.bin`);
  const b = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(b, 0, data);
  const cam = c.cameras.find((x) => x.tag === tag)!;
  return { features: b, viewProj: cam.viewProj, eye: cam.eye, simTime: cam.simTime };
};
const [cur, prev, next] = ["centre", "prev", "next"].map(upload) as [ReturnType<typeof upload>, ReturnType<typeof upload>, ReturnType<typeof upload>];
const dn = new FireDenoiser(device, DENOISE_WEIGHTS, W, H, [w, h]);
const target = device.createTexture({ size: [W, H], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
const read = device.createBuffer({ size: w * h * 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const enc = device.createCommandEncoder();
dn.encode(enc, target.createView(), cur, prev, next, c.spp);
enc.copyBufferToBuffer(dn.result, 0, read, 0, w * h * 32);
device.queue.submit([enc.finish()]);
await read.mapAsync(GPUMapMode.READ);
const got = new Float32Array(read.getMappedRange().slice(0));
const want = new Float32Array(readFileSync(`${dir}/expected.bin`).buffer.slice(0));
// (|a - b| relative to the signal, in the tonemapped space the training measures)
const tm = (x: number) => Math.pow(Math.max(x, 0) / (1 + Math.max(x, 0)), 1 / 2.2);
let worst = 0, sum = 0, n = 0, se = 0;
for (let i = 0; i < w * h; i++) {
  for (let k = 0; k < 6; k++) {
    const a = got[i * 8 + k]!, b = want[i * 6 + k]!;
    const d = Math.abs(tm(a) - tm(b));
    worst = Math.max(worst, d);
    sum += d;
    se += d * d;
    n++;
  }
}
console.log(`WGSL vs PyTorch over ${w}x${h}x6: mean |diff| ${(sum / n).toExponential(2)}, max ${worst.toExponential(2)} (tonemapped), PSNR ${(-10 * Math.log10(se / n)).toFixed(1)} dB`);

if (args.time) {
  // timing at a production size: 3840x2160 with the same frames tiled (content does not matter)
  const [TW, TH] = args.time === "4K" ? [3840, 2160] : String(args.time).split("x").map(Number) as [number, number];
  const big = new FireDenoiser(device, DENOISE_WEIGHTS, TW, TH);
  const fb = device.createBuffer({ size: TW * TH * 19 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const tt = device.createTexture({ size: [TW, TH], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING });
  const frame = { features: fb, viewProj: cur.viewProj, eye: cur.eye, simTime: 0 };
  for (let k = 0; k < 3; k++) {
    const t0 = performance.now();
    const e = device.createCommandEncoder();
    big.encode(e, tt.createView(), frame, frame, frame, 16);
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
    console.log(`${TW}x${TH}: ${((performance.now() - t0) / 1000).toFixed(2)} s`);
  }
}
