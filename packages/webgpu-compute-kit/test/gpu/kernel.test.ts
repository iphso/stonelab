import { beforeAll, describe, expect, it, vi } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { defineKernel, kernelModule } from "../../src/kernel.js";
import { expectKernel, randomFloat32 as randomArray, verifyKernel } from "../../src/verify.js";
import { uniformStruct } from "../../src/uniforms.js";
import { MAX_WORKGROUPS_PER_DIMENSION } from "../../src/dispatch.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const PARAMS = uniformStruct([
  ["n", "u32"],
  ["a", "f32"],
] as const);

const axpySpec = (body: string) => ({
  label: "axpy",
  workgroupSize: 64,
  bindings: {
    params: { uniform: PARAMS },
    x: { storage: "array<f32>" },
    y: { storage: "array<f32>", access: "read_write" },
  },
  body,
} as const);

describe("defineKernel + verifyKernel on the GPU", () => {
  it("passes a correct kernel (odd size: the last workgroup is partial)", async () => {
    const n = 1000;
    const kernel = defineKernel(device, axpySpec("if (index >= params.n) { return; }\ny[index] = params.a * x[index] + y[index];"));
    const report = await expectKernel(device, {
      kernel,
      inputs: { params: { n, a: 2.5 }, x: randomArray(n, 1), y: randomArray(n, 2) },
      dispatch: { count: n },
      reference: ({ params, x, y }) => {
        for (let i = 0; i < params.n; i++) y[i] = Math.fround(params.a * x[i]! + y[i]!);
      },
    });
    expect(report.outputs[0]!.mismatches).toBe(0);
    expect(report.summary()).toMatch(/PASS/);
  });

  it("reports exactly where a wrong kernel goes wrong", async () => {
    const n = 1000;
    // Bug: drops the last element (> instead of >=, inverted).
    const kernel = defineKernel(device, axpySpec("if (index >= params.n - 1u) { return; }\ny[index] = params.a * x[index] + y[index];"));
    const run = () => verifyKernel(device, {
      kernel,
      inputs: { params: { n, a: 2.5 }, x: randomArray(n, 1), y: randomArray(n, 2) },
      dispatch: { count: n },
      reference: ({ params, x, y }) => {
        for (let i = 0; i < params.n; i++) y[i] = Math.fround(params.a * x[i]! + y[i]!);
      },
    });
    const report = await run();
    expect(report.ok).toBe(false);
    expect(report.outputs[0]!.mismatches).toBe(1);
    expect(report.outputs[0]!.first[0]!.index).toBe(999);
    expect(report.summary()).toMatch(/y \(f32 x 1000\): 1 of 1000 differ/);
    await expect(
      expectKernel(device, {
        kernel,
        inputs: { params: { n, a: 2.5 }, x: randomArray(n, 1), y: randomArray(n, 2) },
        dispatch: { count: n },
        reference: ({ params, x, y }) => {
          for (let i = 0; i < params.n; i++) y[i] = Math.fround(params.a * x[i]! + y[i]!);
        },
      }),
    ).rejects.toThrow(/verifyKernel "axpy": FAIL[\s\S]*\[999\] gpu/);
  });

  it("reports a compile error at its body line, quoting it", async () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const kernel = defineKernel(device, axpySpec("if (index >= params.n) { return; }\ny[index] = params.a * x[index] + undefinedThing;"));
    const report = await verifyKernel(device, {
      kernel,
      inputs: { params: { n: 4, a: 1 }, x: new Float32Array(4), y: new Float32Array(4) },
      dispatch: { count: 4 },
      reference: () => {},
    });
    // verifyKernel awaited check(), so the kernel's console fallback stays quiet.
    expect(quiet).not.toHaveBeenCalled();
    quiet.mockRestore();
    expect(report.ok).toBe(false);
    expect(report.error).toMatch(/body line 2, column \d+: .*undefinedThing/);
    expect(report.error).toMatch(/\| y\[index\] = params\.a \* x\[index\] \+ undefinedThing;/);
  });

  it("locates a missing ';' on the body's last line, and errors in the preamble", async () => {
    const missingSemicolon = defineKernel(device, axpySpec("if (index >= params.n) { return; }\ny[index] = params.a * x[index] + y[index]"));
    await expect(missingSemicolon.check()).rejects.toThrow(/end of body \(after body line 2\)[^\n]*\n\s+\| y\[index\] = params\.a \* x\[index\] \+ y\[index\]$/m);
    const badPreamble = defineKernel(device, {
      label: "pre",
      workgroupSize: 64,
      bindings: { y: { storage: "array<f32>", access: "read_write" } },
      preamble: "fn twice(v: f32) -> f32 {\n  return 2.0 * w;\n}",
      body: "y[index] = twice(y[index]);",
    });
    await expect(badPreamble.check()).rejects.toThrow(/preamble line 2, column \d+: .*'w'/);
  });

  it("compares integer and vector outputs (atomics, vec4f), with zero-filled outputs sized by count", async () => {
    const n = 5000;
    const bins = 16;
    const keys = Uint32Array.from({ length: n }, (_, i) => (i * 7919) % bins);
    const kernel = defineKernel(device, {
      label: "histogram+splat",
      workgroupSize: 128,
      bindings: {
        keys: { storage: "array<u32>" },
        counts: { storage: "array<atomic<u32>>", access: "read_write" },
        color: { storage: "array<vec4f>", access: "read_write" },
      },
      body: `if (index >= arrayLength(&keys)) { return; }
let k = keys[index];
atomicAdd(&counts[k], 1u);
color[index] = vec4f(f32(k), f32(k) * 0.5, 1.0, f32(index));`,
    });
    await expectKernel(device, {
      kernel,
      inputs: { keys, counts: bins, color: 4 * n },
      dispatch: { count: n },
      reference: ({ keys, counts, color }) => {
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i]!;
          counts[k]!++;
          color.set([k, k * 0.5, 1, i], 4 * i);
        }
      },
    });
  });

  it("folds a 2D grid back into `index` past 65535 workgroups", async () => {
    const n = (MAX_WORKGROUPS_PER_DIMENSION + 37) * 64;
    const kernel = defineKernel(device, {
      label: "iota",
      workgroupSize: 64,
      bindings: { out: { storage: "array<u32>", access: "read_write" } },
      body: "if (index < arrayLength(&out)) { out[index] = index; }",
    });
    expect(kernel.linearGrid(n).y).toBe(2);
    await expectKernel(device, {
      kernel,
      inputs: { out: n },
      dispatch: { count: n },
      reference: ({ out }) => {
        for (let i = 0; i < out.length; i++) out[i] = i;
      },
    });
  });

  it("kernels with the same bindings run off one bind group (reuse)", async () => {
    const n = 256;
    const scale = defineKernel(device, axpySpec("if (index < params.n) { y[index] = params.a * y[index]; }"));
    const add = defineKernel(device, axpySpec("if (index < params.n) { y[index] = y[index] + x[index]; }"));
    const x = randomArray(n, 3);
    const y0 = randomArray(n, 4);
    const params = scale.createUniform("params", { n, a: 3 });
    const xb = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const yb = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(xb, 0, x);
    device.queue.writeBuffer(yb, 0, y0);
    const bound = scale.bind({ params, x: xb, y: yb });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    bound.runLinear(pass, n);
    add.reuse(bound).runLinear(pass, n);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const { readBuffers } = await import("../../src/buffers.js");
    const [y] = await readBuffers(device, [{ buffer: yb, byteLength: n * 4 }]);
    for (let i = 0; i < n; i++) expect(y![i]).toBe(Math.fround(Math.fround(3 * y0[i]!) + x[i]!));
    for (const b of [params, xb, yb]) b.destroy();
  });
});

describe("kernel modules on the GPU", () => {
  it("locates a compile error inside a module", async () => {
    const helpers = kernelModule({ label: "helpers", wgsl: "fn twice(v: f32) -> f32 {\n  return 2.0 * v;\n}\nfn thrice(v: f32) -> f32 {\n  return 3.0 * nope;\n}" });
    const kernel = defineKernel(device, {
      label: "uses helpers",
      workgroupSize: 64,
      uses: [helpers],
      bindings: { y: { storage: "array<f32>", access: "read_write" } },
      body: "y[index] = thrice(twice(y[index]));",
    });
    await expect(kernel.check()).rejects.toThrow(/module "helpers" line 5, column \d+: .*'nope'[^\n]*\n\s+\| return 3\.0 \* nope;/);
  });
});

describe("verifyKernel integer tolerance", () => {
  it("applies an integer-only tolerance to every output, and returns the compared arrays", async () => {
    const kernel = defineKernel(device, {
      label: "off by one",
      workgroupSize: 64,
      bindings: { out: { storage: "array<i32>", access: "read_write" } },
      body: "if (index < arrayLength(&out)) { out[index] = i32(index) + i32(index % 2u); }",
    });
    const options = {
      kernel,
      inputs: { out: 100 },
      dispatch: { count: 100 },
      reference: ({ out }: { out: Int32Array }) => out.forEach((_, i) => (out[i] = i)),
    };
    const loose = await verifyKernel(device, { ...options, tolerance: { integer: 1 } });
    expect(loose.ok).toBe(true);
    expect(loose.summary()).toMatch(/all match within 1 -- max abs 1/);
    expect(Array.from(loose.outputs[0]!.gpu.slice(0, 4))).toEqual([0, 2, 2, 4]);
    const exact = await verifyKernel(device, options);
    expect(exact.outputs[0]!.mismatches).toBe(50);
  });
});
