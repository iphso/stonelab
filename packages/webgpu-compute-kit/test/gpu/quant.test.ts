import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { createStorageBuffer, readBuffers, uploadTyped } from "../../src/buffers.js";
import { defineKernel } from "../../src/kernel.js";
import { expectKernel, randomFloat32, randomUint32, seededRandom } from "../../src/verify.js";
import { digestHex, digestHost } from "../../src/digest.js";
import {
  calibrateActivationScale,
  packActivationsNCHW,
  packConvWeights,
  packInt8,
  packRows,
  qconv2dHost,
  qconv2dSpec,
  qlinearHost,
  qlinearSpec,
  qlutSpec,
  quantModule,
  quantizeActivations,
  quantizeBias,
  quantizeWeightsPerChannel,
  requantizeHost,
  requantParams,
  siluLut,
  unpackInt8,
} from "../../src/quant.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const i32 = (n: number) => n | 0;

describe("int64 emulation in WGSL", () => {
  it("mulI64 and requantize agree with BigInt on random and edge-case operands", async () => {
    const n = 20_000;
    const rand = seededRandom(21);
    const a = new Int32Array(n);
    const b = new Int32Array(n);
    const edges = [0, 1, -1, 2147483647, -2147483648, 65535, 65536, -65536, 0x7fff0000, 0x12345678];
    for (let i = 0; i < n; i++) {
      a[i] = i < edges.length * edges.length ? edges[i % edges.length]! : i32(Math.floor(rand() * 2 ** 32));
      b[i] = i < edges.length * edges.length ? edges[Math.floor(i / edges.length)]! : i32(Math.floor(rand() * 2 ** 32));
    }
    const shifts = Uint32Array.from({ length: n }, () => 1 + Math.floor(rand() * 62));
    const kernel = defineKernel(device, {
      label: "int64 probe",
      workgroupSize: 64,
      uses: [quantModule],
      bindings: {
        a: { storage: "array<i32>" },
        b: { storage: "array<i32>" },
        shifts: { storage: "array<u32>" },
        product: { storage: "array<vec2u>", access: "read_write" },
        rq: { storage: "array<i32>", access: "read_write" },
      },
      body: `if (index >= arrayLength(&a)) { return; }
product[index] = mulI64(a[index], b[index]);
rq[index] = requantize(a[index], bitcast<u32>(b[index]) & 0x7fffffffu, shifts[index]);`,
    });
    await expectKernel(device, {
      kernel,
      inputs: { a, b, shifts, product: 2 * n, rq: n },
      dispatch: { count: n },
      reference: ({ product, rq }) => {
        for (let i = 0; i < n; i++) {
          const p = BigInt.asUintN(64, BigInt(a[i]!) * BigInt(b[i]!));
          product[2 * i] = Number(p & 0xffffffffn);
          product[2 * i + 1] = Number(p >> 32n);
          rq[i] = requantizeHost(a[i]!, (b[i]! >>> 0) & 0x7fffffff, shifts[i]!);
        }
      },
      tolerance: { integer: 0 },
    });
  });
});

/** A random quantized linear layer: float weights/activations quantized by the helpers. */
function linearCase(rows: number, k: number, n: number, seed: number, withBias: boolean, withLut: boolean) {
  const wf = randomFloat32(n * k, seed, -1, 1);
  const xf = randomFloat32(rows * k, seed + 1, -3, 3);
  const bf = randomFloat32(n, seed + 2, -2, 2);
  const { q: wq, scales } = quantizeWeightsPerChannel(wf, n);
  const scaleX = calibrateActivationScale(xf);
  const xq = quantizeActivations(xf, scaleX);
  // The output scale from the float result's range.
  let maxY = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < n; c++) {
      let acc = withBias ? bf[c]! : 0;
      for (let i = 0; i < k; i++) acc += xf[r * k + i]! * wf[c * k + i]!;
      maxY = Math.max(maxY, Math.abs(acc));
    }
  }
  const scaleY = maxY / 127;
  const requant = requantParams(scaleX, scales, scaleY);
  const bias = withBias ? quantizeBias(bf, scaleX, scales) : new Int32Array(n);
  const lut = withLut ? siluLut(scaleY, scaleY / 2) : undefined;
  const expected = qlinearHost({ x: xq, w: wq, rows, k, n, bias: withBias ? bias : undefined, requant, lut });
  return { x: packRows(xq, rows, k), w: packRows(wq, n, k), bias, requant, lut, expected: packRows(expected, rows, n), scaleY };
}

describe("qlinear", () => {
  it.each([
    { rows: 7, k: 32, n: 20, bias: false, lut: false },
    { rows: 33, k: 100, n: 64, bias: true, lut: false },
    { rows: 16, k: 64, n: 32, bias: true, lut: true },
    { rows: 9, k: 13, n: 6, bias: true, lut: true }, // k and n padded (13 -> 16, 6 -> 8)
  ])("matches the CPU reference exactly: rows $rows, k $k, n $n, bias $bias, lut $lut", async ({ rows, k, n, bias, lut }) => {
    const c = linearCase(rows, k, n, 100 + n, bias, lut);
    const n4 = Math.ceil(n / 4);
    const k4 = Math.ceil(k / 4);
    const params = { rows, k4, n, n4, hasBias: bias ? 1 : 0 };
    const common = { x: c.x, w: c.w, bias: c.bias, requant: c.requant, y: rows * n4 };
    const reference = ({ y }: { y: Uint32Array }) => y.set(c.expected);
    if (lut) {
      await expectKernel(device, { kernel: defineKernel(device, qlinearSpec({ lut: true })), inputs: { params, ...common, lut: c.lut! }, dispatch: { count: rows * n4 }, reference, tolerance: { integer: 0 } });
    } else {
      await expectKernel(device, { kernel: defineKernel(device, qlinearSpec()), inputs: { params, ...common }, dispatch: { count: rows * n4 }, reference, tolerance: { integer: 0 } });
    }
  });

  it("a wrong reference is caught (the exact comparison has teeth)", async () => {
    const c = linearCase(5, 16, 8, 7, true, false);
    const { verifyKernel } = await import("../../src/verify.js");
    const report = await verifyKernel(device, {
      kernel: defineKernel(device, qlinearSpec()),
      inputs: { params: { rows: 5, k4: 4, n: 8, n4: 2, hasBias: 0 }, x: c.x, w: c.w, bias: c.bias, requant: c.requant, y: 10 },
      dispatch: { count: 10 },
      reference: ({ y }) => y.set(c.expected), // expected was computed with the bias
      tolerance: { integer: 0 },
    });
    expect(report.ok).toBe(false);
  });
});

/** A random quantized conv layer, as `linearCase`. */
function convCase(batch: number, cin: number, cout: number, h: number, w: number, ks: number, seed: number, withBias: boolean, withLut: boolean) {
  const wf = randomFloat32(cout * cin * ks * ks, seed, -1, 1);
  const xf = randomFloat32(batch * cin * h * w, seed + 1, -2, 2);
  const bf = randomFloat32(cout, seed + 2, -1, 1);
  const { q: wq, scales } = quantizeWeightsPerChannel(wf, cout);
  const scaleX = calibrateActivationScale(xf);
  const xq = quantizeActivations(xf, scaleX);
  // An output scale near the float result's typical range (the exact value doesn't matter
  // for an exactness test; it just keeps the int8 outputs from all saturating).
  const scaleY = (scaleX * Math.max(...scales) * 127 * Math.sqrt(cin * ks * ks)) / 127;
  const requant = requantParams(scaleX, scales, scaleY);
  const bias = withBias ? quantizeBias(bf, scaleX, scales) : new Int32Array(cout);
  const lut = withLut ? siluLut(scaleY, scaleY / 2) : undefined;
  const expected = qconv2dHost({ x: xq, w: wq, batch, cin, height: h, width: w, cout, kernelSize: ks, bias: withBias ? bias : undefined, requant, lut });
  return {
    x: packActivationsNCHW(xq, batch, cin, h, w),
    w: packConvWeights(wq, cout, cin, ks),
    bias,
    requant,
    lut,
    expected: packActivationsNCHW(expected, batch, cout, h, w),
  };
}

describe("qconv2d", () => {
  it.each([
    { batch: 1, cin: 8, cout: 8, h: 9, w: 7, ks: 3, bias: false, lut: false },
    { batch: 2, cin: 11, cout: 6, h: 12, w: 10, ks: 3, bias: true, lut: true }, // channel padding (11 -> 12, 6 -> 8)
    { batch: 1, cin: 16, cout: 12, h: 16, w: 16, ks: 1, bias: true, lut: false },
    { batch: 1, cin: 5, cout: 4, h: 3, w: 3, ks: 3, bias: false, lut: false }, // every pixel touches the padding
  ])("matches the CPU reference exactly: $ks x $ks, $batch x $cin -> $cout, $h x $w, bias $bias, lut $lut", async ({ batch, cin, cout, h, w, ks, bias, lut }) => {
    const c = convCase(batch, cin, cout, h, w, ks, 200 + cin + cout, bias, lut);
    const cin4 = Math.ceil(cin / 4);
    const cout4 = Math.ceil(cout / 4);
    const params = { batch, cin4, height: h, width: w, cout, cout4, hasBias: bias ? 1 : 0 };
    const outputs = batch * cout4 * h * w;
    const common = { x: c.x, w: c.w, bias: c.bias, requant: c.requant, y: outputs };
    const reference = ({ y }: { y: Uint32Array }) => y.set(c.expected);
    if (lut) {
      await expectKernel(device, { kernel: defineKernel(device, qconv2dSpec({ kernelSize: ks, lut: true })), inputs: { params, ...common, lut: c.lut! }, dispatch: { count: outputs }, reference, tolerance: { integer: 0 } });
    } else {
      await expectKernel(device, { kernel: defineKernel(device, qconv2dSpec({ kernelSize: ks })), inputs: { params, ...common }, dispatch: { count: outputs }, reference, tolerance: { integer: 0 } });
    }
  });

  it("gives the same bytes under other workgroup sizes and dispatch shapes (digests match)", async () => {
    const [batch, cin, cout, h, w, ks] = [1, 16, 16, 24, 20, 3];
    const c = convCase(batch, cin, cout, h, w, ks, 300, true, true);
    const outputs = batch * (cout / 4) * h * w;
    const inputs = { params: { batch, cin4: cin / 4, height: h, width: w, cout, cout4: cout / 4, hasBias: 1 }, x: c.x, w: c.w, bias: c.bias, requant: c.requant, lut: c.lut!, y: outputs };
    const expected = digestHex(digestHost(c.expected));
    const digests = new Set<string>();
    for (const [workgroupSize, dispatch] of [
      [64, { count: outputs }],
      [256, { count: outputs }],
      [32, { workgroups: [Math.ceil(outputs / 32 / 5), 5] }],
      [1, { workgroups: [outputs] }],
    ] as const) {
      const report = await expectKernel(device, {
        kernel: defineKernel(device, qconv2dSpec({ kernelSize: ks, lut: true, workgroupSize })),
        inputs,
        dispatch,
        reference: ({ y }) => y.set(c.expected),
        tolerance: { integer: 0 },
      });
      digests.add(digestHex(digestHost(report.outputs[0]!.gpu)));
    }
    expect([...digests]).toEqual([expected]);
  });
});

describe("qlut", () => {
  it("applies the table to every packed element", async () => {
    const n = 10_000;
    const x = randomUint32(n, 31);
    const lut = siluLut(0.05, 0.03);
    await expectKernel(device, {
      kernel: defineKernel(device, qlutSpec),
      inputs: { lut, x, y: n },
      dispatch: { count: n },
      reference: ({ y }) => {
        const v = unpackInt8(x);
        y.set(packInt8(v.map((q) => lut[q + 128]!)));
      },
      tolerance: { integer: 0 },
    });
  });

  it("the same kernel run twice on the GPU gives one digest", async () => {
    const n = 4096;
    const x = uploadTyped(device, randomUint32(n, 32));
    const lut = uploadTyped(device, siluLut(0.05, 0.03));
    const y = createStorageBuffer(device, 4 * n, GPUBufferUsage.COPY_SRC);
    const kernel = defineKernel(device, qlutSpec);
    const seen = new Set<string>();
    for (let run = 0; run < 2; run++) {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      kernel.bind({ lut, x, y }).runLinear(pass, n);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const [out] = await readBuffers(device, [{ buffer: y, byteLength: 4 * n }], "u32");
      seen.add(digestHex(digestHost(out!)));
    }
    expect(seen.size).toBe(1);
    for (const b of [x, lut, y]) b.destroy();
  });
});
