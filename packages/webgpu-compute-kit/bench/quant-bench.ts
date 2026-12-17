// npm run bench:quant [-- --gpu=0|1]
//
// Throughput of the integer qconv2d against an f32 direct convolution of the same structure
// (one invocation per pixel and four output channels, channels packed in fours: vec4f
// instead of four int8 in a u32), on decoder-like shapes, as a paired A/B (measureGpuPaired)
// so a shared GPU doesn't distort the ratio. This is the number that says whether integer
// inference costs more than float inference on the same hardware, before any tiling.

import { installNodeWebGpu, selectNvidiaGpu, describeNvidiaGpu } from "./node-gpu.mjs";
import { requestComputeDevice } from "../src/device.js";
import { createStorageBuffer, uploadTyped } from "../src/buffers.js";
import { defineKernel } from "../src/kernel.js";
import { measureGpuPaired } from "../src/bench.js";
import { pairedRatio, formatPairedRatio, summarize } from "../src/bench-stats.js";
import { randomFloat32, randomUint32 } from "../src/verify.js";
import { qconv2dSpec, QCONV_PARAMS } from "../src/quant.js";

const gpuArg = process.argv.find((a) => a.startsWith("--gpu="));
const { load } = await selectNvidiaGpu(gpuArg ? Number(gpuArg.slice(6)) : "auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } });
console.log(describeNvidiaGpu(load));

/** The f32 twin of qconv2dSpec: same mapping, same loop order, vec4f channel groups. */
function fconv2dSpec(ks: number) {
  const pad = (ks - 1) / 2;
  return {
    label: `fconv2d${ks}x${ks}`,
    workgroupSize: 64,
    bindings: {
      params: { uniform: QCONV_PARAMS },
      x: { storage: "array<vec4f>" },
      w: { storage: "array<vec4f>" },
      bias: { storage: "array<f32>" },
      y: { storage: "array<vec4f>", access: "read_write" },
    },
    preamble: `const KS = ${ks}u;\nconst PAD = ${pad}i;`,
    body: `let plane = params.height * params.width;
if (index >= params.batch * params.cout4 * plane) { return; }
let px = index % params.width;
let py = (index / params.width) % params.height;
let co4 = (index / plane) % params.cout4;
let b = index / (plane * params.cout4);
let cin4 = params.cin4;
var acc = vec4f(0.0);
for (var ky = 0u; ky < KS; ky = ky + 1u) {
  let iy = i32(py) + i32(ky) - PAD;
  if (iy < 0 || iy >= i32(params.height)) { continue; }
  for (var kx = 0u; kx < KS; kx = kx + 1u) {
    let ix = i32(px) + i32(kx) - PAD;
    if (ix < 0 || ix >= i32(params.width)) { continue; }
    let tap = ky * KS + kx;
    let xBase = (b * cin4 * params.height + u32(iy)) * params.width + u32(ix);
    for (var ci4 = 0u; ci4 < cin4; ci4 = ci4 + 1u) {
      let xv = x[xBase + ci4 * plane];
      let wBase = ((co4 * 4u) * cin4 + ci4) * (KS * KS) + tap;
      let wStride = cin4 * KS * KS;
      acc.x = acc.x + dot(xv, w[wBase]);
      acc.y = acc.y + dot(xv, w[wBase + wStride]);
      acc.z = acc.z + dot(xv, w[wBase + 2u * wStride]);
      acc.w = acc.w + dot(xv, w[wBase + 3u * wStride]);
    }
  }
}
let co = co4 * 4u;
y[index] = acc + vec4f(bias[co], bias[co + 1u], bias[co + 2u], bias[co + 3u]);`,
  } as const;
}

for (const { cin, cout, h, w, ks } of [
  { cin: 64, cout: 64, h: 128, w: 128, ks: 3 },
  { cin: 64, cout: 64, h: 128, w: 128, ks: 1 },
  { cin: 192, cout: 192, h: 64, w: 64, ks: 3 },
]) {
  const batch = 1;
  const outputs = batch * (cout / 4) * h * w;
  const params = { batch, cin4: cin / 4, height: h, width: w, cout, cout4: cout / 4, hasBias: 1 };
  const q = defineKernel(device, qconv2dSpec({ kernelSize: ks, lut: true }));
  const f = defineKernel(device, fconv2dSpec(ks));
  await Promise.all([q.check(), f.check()]);
  const xWords = batch * (cin / 4) * h * w;
  const wWords = cout * (cin / 4) * ks * ks;
  const qb = {
    params: q.createUniform("params", params),
    x: uploadTyped(device, randomUint32(xWords, 1)),
    w: uploadTyped(device, randomUint32(wWords, 2)),
    bias: uploadTyped(device, new Int32Array(cout)),
    requant: uploadTyped(device, Uint32Array.from({ length: 2 * cout }, (_, i) => (i % 2 ? 40 : 2 ** 30))),
    lut: uploadTyped(device, Int32Array.from({ length: 256 }, (_, i) => i - 128)),
    y: createStorageBuffer(device, 4 * outputs),
  };
  const fb = {
    params: f.createUniform("params", params),
    x: uploadTyped(device, randomFloat32(4 * xWords, 3)),
    w: uploadTyped(device, randomFloat32(4 * wWords, 4)),
    bias: uploadTyped(device, new Float32Array(cout)),
    y: createStorageBuffer(device, 16 * outputs),
  };
  const qBound = q.bind(qb);
  const fBound = f.bind(fb);
  const sample = (bound: typeof qBound, label: string) => (profiler: import("../src/profiler.js").TimestampProfiler) => {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass({ timestampWrites: profiler.timestampWrites(label) });
    bound.runLinear(pass, outputs);
    pass.end();
    device.queue.submit([encoder.finish()]);
  };
  const [fs, qs] = await measureGpuPaired(device, { samples: 40, variants: [sample(fBound, "conv"), sample(qBound, "conv")] });
  const macs = outputs * 4 * cin * ks * ks;
  const fStats = summarize(fs!.conv!);
  const qStats = summarize(qs!.conv!);
  console.log(
    `${ks}x${ks} ${cin}->${cout} ${h}x${w}: f32 ${fStats.median.toFixed(3)} ms (${(macs / fStats.median / 1e9).toFixed(2)} TMAC/s), int8 ${qStats.median.toFixed(3)} ms (${(macs / qStats.median / 1e9).toFixed(2)} TMAC/s); int8/f32 ${formatPairedRatio(pairedRatio(fs!.conv!, qs!.conv!))}`,
  );
  for (const b of [...Object.values(qb), ...Object.values(fb)]) b.destroy();
}
device.destroy();
