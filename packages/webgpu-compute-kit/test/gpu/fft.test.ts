import { beforeAll, expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { createStorageBuffer, readBuffers } from "../../src/buffers.js";
import { PipelineCache } from "../../src/pipeline.js";
import { Fft2D, type FftOptions } from "../../src/fft.js";

let device: GPUDevice;
let pipelines: PipelineCache;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
  pipelines = new PipelineCache(device);
});

/** 2D DFT in float64 of `lanes` interleaved complex signals per element: separably, a 1D DFT
 * along every row and then every column (O(n^3), so 512 x 512 stays quick). */
function dft2(data: Float64Array, n: number, layers: number, lanes: number, inverse: boolean, scale: number): Float64Array {
  const sign = inverse ? 1 : -1;
  const stride = 2 * lanes;
  const cos = new Float64Array(n);
  const sin = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    cos[i] = Math.cos((sign * 2 * Math.PI * i) / n);
    sin[i] = Math.sin((sign * 2 * Math.PI * i) / n);
  }
  const line = (src: Float64Array, dst: Float64Array, at: (i: number) => number, lane: number, s: number) => {
    for (let k = 0; k < n; k++) {
      let re = 0;
      let im = 0;
      for (let x = 0; x < n; x++) {
        const i = at(x) + 2 * lane;
        const t = (k * x) % n;
        re += src[i]! * cos[t]! - src[i + 1]! * sin[t]!;
        im += src[i]! * sin[t]! + src[i + 1]! * cos[t]!;
      }
      const o = at(k) + 2 * lane;
      dst[o] = re * s;
      dst[o + 1] = im * s;
    }
  };
  const rows = new Float64Array(data.length);
  const out = new Float64Array(data.length);
  for (let l = 0; l < layers; l++)
    for (let lane = 0; lane < lanes; lane++)
      for (let r = 0; r < n; r++) line(data, rows, (x) => ((l * n + r) * n + x) * stride, lane, 1);
  for (let l = 0; l < layers; l++)
    for (let lane = 0; lane < lanes; lane++)
      for (let c = 0; c < n; c++) line(rows, out, (y) => ((l * n + y) * n + c) * stride, lane, scale);
  return out;
}

async function check(options: FftOptions): Promise<number> {
  const n = options.size;
  const layers = options.layers ?? 1;
  const lanes = options.element === "vec4f" ? 2 : 1;
  const count = n * n * layers * 2 * lanes;
  let seed = 12345;
  const random = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32) * 2 - 1;
  const input = new Float32Array(count).map(() => random());
  const buffer = createStorageBuffer(device, count * 4);
  device.queue.writeBuffer(buffer, 0, input);
  const fft = new Fft2D(pipelines, buffer, options);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  fft.encode(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const [read] = await readBuffers(device, [{ buffer, byteLength: count * 4 }], "f32");
  buffer.destroy();
  const expected = dft2(Float64Array.from(input), n, layers, lanes, options.inverse ?? false, options.scale ?? 1);
  // Error relative to the transform's size (each output sums n^2 unit-sized terms).
  let worst = 0;
  const norm = n * (options.scale ?? 1);
  for (let i = 0; i < count; i++) worst = Math.max(worst, Math.abs(read![i]! - expected[i]!) / norm);
  return worst;
}

for (const size of [2, 4, 16, 64]) {
  it(`forward ${size}x${size} matches the DFT`, async () => expect(await check({ size })).toBeLessThan(1e-5));
}
it("inverse, scaled, two layers", async () => expect(await check({ size: 32, layers: 2, inverse: true, scale: 1 / 1024 })).toBeLessThan(1e-5));
it("vec4f elements: two signals at once", async () => expect(await check({ size: 16, element: "vec4f", inverse: true })).toBeLessThan(1e-5));
it("more lines than threads (512: two butterflies per thread)", async () => expect(await check({ size: 512, layers: 1 })).toBeLessThan(1e-4), 120_000);

it("an inverse undoes a forward", async () => {
  const n = 256;
  const input = new Float32Array(n * n * 2).map((_, i) => Math.sin(i * 0.37) + 0.25 * Math.cos(i * 1.9));
  const buffer = createStorageBuffer(device, input.byteLength);
  device.queue.writeBuffer(buffer, 0, input);
  const forward = new Fft2D(pipelines, buffer, { size: n });
  const inverse = new Fft2D(pipelines, buffer, { size: n, inverse: true, scale: 1 / (n * n) });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  forward.encode(pass);
  inverse.encode(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const [read] = await readBuffers(device, [{ buffer, byteLength: input.byteLength }], "f32");
  buffer.destroy();
  let worst = 0;
  for (let i = 0; i < input.length; i++) worst = Math.max(worst, Math.abs(read![i]! - input[i]!));
  expect(worst).toBeLessThan(1e-4);
});
