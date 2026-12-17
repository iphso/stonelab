// The determinism probe: fixed seeded inputs through the kit's integer primitives (digest,
// fixed-point sum, qlinear, qconv2d), each result digested to 16 hex characters. Run on any
// device -- Dawn in Node (test/gpu/determinism.test.ts), Chrome (bench/determinism-chrome.mjs),
// a phone -- and compare the table against bench/determinism-golden.json. Every case also has
// a CPU-computed `expected` digest, which is the actual ground truth: a GPU that differs from
// it is wrong, not merely different.

import { createStorageBuffer, readBuffers, uploadTyped } from "../src/buffers.js";
import { defineKernel } from "../src/kernel.js";
import { randomFloat32, randomUint32 } from "../src/verify.js";
import { digestBuffer, digestHex, digestHost, type Digest } from "../src/digest.js";
import { GpuFixedSum, fixedSumHost, toFixed } from "../src/fixed.js";
import {
  calibrateActivationScale,
  packActivationsNCHW,
  packConvWeights,
  packRows,
  qconv2dHost,
  qconv2dSpec,
  qlinearHost,
  qlinearSpec,
  quantizeActivations,
  quantizeBias,
  quantizeWeightsPerChannel,
  requantParams,
  siluLut,
} from "../src/quant.js";

export interface DeterminismCase {
  name: string;
  /** The GPU's result, as 16 hex characters. */
  gpu: string;
  /** The CPU reference's, computed from the same inputs. */
  expected: string;
}

export interface DeterminismResult {
  adapter: string;
  cases: DeterminismCase[];
}

/** `adapter.info` as one line, or `fallback` (a Node run's nvidia-smi name) when Dawn leaves
 * it empty. Prefixed with the runtime, since the same GPU may compile WGSL differently
 * under Chrome and under Dawn in Node. */
export function adapterName(adapter: GPUAdapter, runtime: string, fallback: string | null = null): string {
  const info = adapter.info;
  const parts = info ? [info.vendor, info.architecture, info.device, info.description].filter((p) => p && p.trim()) : [];
  return `${runtime}: ${parts.length ? parts.join(" ") : (fallback ?? "unknown adapter")}`;
}

const hexI32 = (v: number) => (v >>> 0).toString(16).padStart(8, "0");

async function run(device: GPUDevice, encode: (pass: GPUComputePassEncoder) => void): Promise<void> {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  encode(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

async function digestCase(device: GPUDevice): Promise<DeterminismCase> {
  const words = randomUint32(70_001, 1001);
  const buffer = uploadTyped(device, words);
  const gpu = await digestBuffer(device, buffer, words.length);
  buffer.destroy();
  return { name: "digest/u32x70001", gpu: digestHex(gpu), expected: digestHex(digestHost(words)) };
}

async function fixedSumCase(device: GPUDevice): Promise<DeterminismCase> {
  const count = 123_457;
  const scale = 2 ** 20;
  const a = randomFloat32(count, 1002, -4, 4);
  const b = randomFloat32(count, 1003, -4, 4);
  const ab = uploadTyped(device, a);
  const bb = uploadTyped(device, b);
  const out = createStorageBuffer(device, 4, GPUBufferUsage.COPY_SRC);
  const sum = new GpuFixedSum(device, { label: "det/dot", scale, inputs: [{ name: "a", type: "f32" }, { name: "b", type: "f32" }], map: "a[i] * b[i]" });
  const bound = sum.bind([ab, bb], count, out);
  await run(device, (pass) => bound.encode(pass));
  const [result] = await readBuffers(device, [{ buffer: out, byteLength: 4 }], "i32");
  bound.destroy();
  for (const x of [ab, bb, out]) x.destroy();
  const terms = Int32Array.from({ length: count }, (_, i) => toFixed(Math.fround(a[i]! * b[i]!), scale));
  return { name: "fixedSum/dot-x123457@2^20", gpu: `${"0".repeat(8)}${hexI32(result![0]!)}`, expected: `${"0".repeat(8)}${hexI32(fixedSumHost(terms))}` };
}

async function readDigest(device: GPUDevice, buffer: GPUBuffer, byteLength: number): Promise<Digest> {
  const [words] = await readBuffers(device, [{ buffer, byteLength }], "u32");
  return digestHost(words!);
}

async function qlinearCase(device: GPUDevice): Promise<DeterminismCase> {
  const [rows, k, n] = [33, 100, 64];
  const wf = randomFloat32(n * k, 1004, -1, 1);
  const xf = randomFloat32(rows * k, 1005, -3, 3);
  const bf = randomFloat32(n, 1006, -2, 2);
  const { q: wq, scales } = quantizeWeightsPerChannel(wf, n);
  const scaleX = calibrateActivationScale(xf);
  const xq = quantizeActivations(xf, scaleX);
  const scaleY = (scaleX * Math.max(...scales) * 127 * Math.sqrt(k)) / 127;
  const requant = requantParams(scaleX, scales, scaleY);
  const bias = quantizeBias(bf, scaleX, scales);
  const lut = siluLut(scaleY, scaleY / 2);
  const expected = packRows(qlinearHost({ x: xq, w: wq, rows, k, n, bias, requant, lut }), rows, n);
  const kernel = defineKernel(device, qlinearSpec({ lut: true }));
  const n4 = n / 4;
  const buffers = {
    params: kernel.createUniform("params", { rows, k4: k / 4, n, n4, hasBias: 1 }),
    x: uploadTyped(device, packRows(xq, rows, k)),
    w: uploadTyped(device, packRows(wq, n, k)),
    bias: uploadTyped(device, bias),
    requant: uploadTyped(device, requant),
    lut: uploadTyped(device, lut),
    y: createStorageBuffer(device, 4 * rows * n4, GPUBufferUsage.COPY_SRC),
  };
  await run(device, (pass) => kernel.bind(buffers).runLinear(pass, rows * n4));
  const gpu = await readDigest(device, buffers.y, 4 * rows * n4);
  for (const b of Object.values(buffers)) b.destroy();
  return { name: "qlinear/33x100x64+bias+silu", gpu: digestHex(gpu), expected: digestHex(digestHost(expected)) };
}

async function qconvCase(device: GPUDevice, ks: number, seed: number): Promise<DeterminismCase> {
  const [batch, cin, cout, h, w] = [1, 16, 16, 24, 20];
  const wf = randomFloat32(cout * cin * ks * ks, seed, -1, 1);
  const xf = randomFloat32(batch * cin * h * w, seed + 1, -2, 2);
  const bf = randomFloat32(cout, seed + 2, -1, 1);
  const { q: wq, scales } = quantizeWeightsPerChannel(wf, cout);
  const scaleX = calibrateActivationScale(xf);
  const xq = quantizeActivations(xf, scaleX);
  const scaleY = (scaleX * Math.max(...scales) * 127 * Math.sqrt(cin * ks * ks)) / 127;
  const requant = requantParams(scaleX, scales, scaleY);
  const bias = quantizeBias(bf, scaleX, scales);
  const lut = siluLut(scaleY, scaleY / 2);
  const expected = packActivationsNCHW(qconv2dHost({ x: xq, w: wq, batch, cin, height: h, width: w, cout, kernelSize: ks, bias, requant, lut }), batch, cout, h, w);
  const kernel = defineKernel(device, qconv2dSpec({ kernelSize: ks, lut: true }));
  const outputs = batch * (cout / 4) * h * w;
  const buffers = {
    params: kernel.createUniform("params", { batch, cin4: cin / 4, height: h, width: w, cout, cout4: cout / 4, hasBias: 1 }),
    x: uploadTyped(device, packActivationsNCHW(xq, batch, cin, h, w)),
    w: uploadTyped(device, packConvWeights(wq, cout, cin, ks)),
    bias: uploadTyped(device, bias),
    requant: uploadTyped(device, requant),
    lut: uploadTyped(device, lut),
    y: createStorageBuffer(device, 4 * outputs, GPUBufferUsage.COPY_SRC),
  };
  await run(device, (pass) => kernel.bind(buffers).runLinear(pass, outputs));
  const gpu = await readDigest(device, buffers.y, 4 * outputs);
  for (const b of Object.values(buffers)) b.destroy();
  return { name: `qconv2d/${ks}x${ks}-16to16-24x20+bias+silu`, gpu: digestHex(gpu), expected: digestHex(digestHost(expected)) };
}

/** Runs every case on `device`. */
export async function runDeterminismCases(device: GPUDevice): Promise<DeterminismCase[]> {
  return [await digestCase(device), await fixedSumCase(device), await qlinearCase(device), await qconvCase(device, 3, 1007), await qconvCase(device, 1, 1010)];
}

export interface Golden {
  /** The CPU-reference digests (identical on every machine, or the module changed). */
  expected: Record<string, string>;
  /** Per adapter name: what that device produced, and when. */
  adapters: Record<string, { date: string; digests: Record<string, string> }>;
}

/** Lines for a terminal: the table, and how it compares with the golden file. */
export function formatDeterminism(adapter: string, cases: DeterminismCase[], golden: Golden | null): { lines: string[]; ok: boolean; known: boolean } {
  const lines = [`determinism probe on ${adapter}`];
  let ok = true;
  const recorded = golden?.adapters[adapter]?.digests ?? null;
  for (const c of cases) {
    const flags: string[] = [];
    if (c.gpu !== c.expected) {
      flags.push(`DIFFERS FROM CPU (${c.expected})`);
      ok = false;
    }
    if (recorded) {
      if (recorded[c.name] === undefined) flags.push("not in golden");
      else if (recorded[c.name] !== c.gpu) {
        flags.push(`DIFFERS FROM GOLDEN (${recorded[c.name]})`);
        ok = false;
      }
    } else if (golden && golden.expected[c.name] !== undefined && golden.expected[c.name] !== c.gpu) {
      flags.push(`differs from golden expected (${golden.expected[c.name]})`);
      ok = false;
    }
    lines.push(`  ${c.name.padEnd(40)} ${c.gpu}${flags.length ? "  <- " + flags.join("; ") : ""}`);
  }
  lines.push(recorded ? `  (compared with the golden entry for this adapter)` : `  (no golden entry for this adapter; compare the column above across machines)`);
  return { lines, ok, known: recorded !== null };
}
