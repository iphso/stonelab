import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { defineKernel, kernelModule, type KernelModule } from "../src/kernel.js";
import { uniformStruct } from "../src/uniforms.js";
import { MAX_WORKGROUPS_PER_DIMENSION } from "../src/dispatch.js";

const PARAMS = uniformStruct([
  ["n", "u32"],
  ["a", "f32"],
] as const);

function axpy(device: GPUDevice) {
  return defineKernel(device, {
    label: "axpy",
    workgroupSize: 64,
    bindings: {
      params: { uniform: PARAMS },
      x: { storage: "array<f32>" },
      y: { storage: "array<f32>", access: "read_write" },
    },
    body: `if (index >= params.n) { return; }
y[index] = params.a * x[index] + y[index];`,
  });
}

const storage = (device: GPUDevice, size: number) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

describe("defineKernel: generated WGSL and layout", () => {
  it("declares bindings in spec order, with the uniform struct and the entry point", () => {
    const { device } = createMockDevice();
    const k = axpy(device);
    expect(k.bindingNames).toEqual(["params", "x", "y"]);
    expect(k.wgsl).toContain("struct Params {\n  n: u32,\n  a: f32,\n}");
    expect(k.wgsl).toContain("@group(0) @binding(0) var<uniform> params: Params;");
    expect(k.wgsl).toContain("@group(0) @binding(1) var<storage, read> x: array<f32>;");
    expect(k.wgsl).toContain("@group(0) @binding(2) var<storage, read_write> y: array<f32>;");
    expect(k.wgsl).toContain("@compute @workgroup_size(64, 1, 1)");
    expect(k.wgsl).toContain("let index = gid.x + gid.y * nwg.x * 64u;");
  });

  it("builds an explicit layout: uniform with its struct size, read-only and writable storage", () => {
    const { device } = createMockDevice();
    const k = axpy(device);
    const { entries } = (k.bindGroupLayout as unknown as { descriptor: GPUBindGroupLayoutDescriptor }).descriptor;
    expect([...entries].map((e) => e.buffer)).toEqual([
      { type: "uniform", minBindingSize: PARAMS.byteSize },
      { type: "read-only-storage" },
      { type: "storage" },
    ]);
    expect([...entries].every((e) => e.visibility === GPUShaderStage.COMPUTE)).toBe(true);
  });

  it("compiles identical WGSL once per device", () => {
    const { device, pipelinesCreated } = createMockDevice();
    const a = axpy(device);
    const b = axpy(device);
    expect(pipelinesCreated).toHaveLength(1);
    expect(a.pipeline).toBe(b.pipeline);
    defineKernel(device, { label: "other", workgroupSize: 64, bindings: { y: { storage: "array<f32>", access: "read_write" } }, body: "y[index] = 1.0;" });
    expect(pipelinesCreated).toHaveLength(2);
  });

  it("accepts a 3D workgroup size, and plain-typed uniforms", () => {
    const { device } = createMockDevice();
    const k = defineKernel(device, {
      label: "fill3d",
      workgroupSize: [4, 4, 4],
      bindings: { color: { uniform: "vec4f" }, out: { storage: "array<vec4f>", access: "read_write" } },
      body: "out[li] = color;",
    });
    expect(k.wgsl).toContain("@group(0) @binding(0) var<uniform> color: vec4f;");
    expect(k.wgsl).toContain("@compute @workgroup_size(4, 4, 4)");
  });
});

describe("defineKernel: rejects what would fail later", () => {
  const body = "y[index] = 0.0;";
  const y = { storage: "array<f32>", access: "read_write" } as const;

  it("a reserved word as a binding name (Ember's `active` bug)", () => {
    const { device } = createMockDevice();
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, bindings: { active: y }, body })).toThrow(/"active" is a WGSL reserved word/);
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, bindings: { filter: y }, body })).toThrow(/reserved word/);
  });

  it("a reserved word declared in the body or preamble", () => {
    const { device } = createMockDevice();
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, bindings: { y }, body: "let target = 1.0; y[index] = target;" })).toThrow(/body declares "target"/);
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, bindings: { y }, preamble: "fn patch() {}", body })).toThrow(/preamble declares "patch"/);
  });

  it("an @binding written by hand", () => {
    const { device } = createMockDevice();
    expect(() =>
      defineKernel(device, { label: "k", workgroupSize: 64, bindings: { y }, preamble: "@group(0) @binding(3) var<storage, read> z: array<f32>;", body }),
    ).toThrow(/declare every binding in `bindings`/);
  });

  it("invalid workgroup sizes and empty bindings", () => {
    const { device } = createMockDevice();
    expect(() => defineKernel(device, { label: "k", workgroupSize: 0, bindings: { y }, body })).toThrow(/workgroupSize/);
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, bindings: {}, body })).toThrow(/at least one binding/);
  });
});

describe("Kernel.bind", () => {
  it("binds by name, in binding order", () => {
    const { device, bindGroupsCreated } = createMockDevice();
    const k = axpy(device);
    const params = k.createUniform("params", { n: 10, a: 2 });
    const x = storage(device, 40);
    const y = storage(device, 40);
    k.bind({ y, x, params });
    expect(bindGroupsCreated.at(-1)).toEqual([
      { binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: x } },
      { binding: 2, resource: { buffer: y } },
    ]);
  });

  it("names missing and unknown bindings", () => {
    const { device } = createMockDevice();
    const k = axpy(device);
    const x = storage(device, 40);
    expect(() => k.bind({ x, z: x } as never)).toThrow(/missing params, y; unknown z \(expects params, x, y\)/);
  });

  it("rejects a buffer without the usage its binding needs", () => {
    const { device } = createMockDevice();
    const k = axpy(device);
    const params = k.createUniform("params", { n: 10, a: 2 });
    const x = storage(device, 40);
    const noStorage = device.createBuffer({ size: 40, usage: GPUBufferUsage.COPY_DST });
    expect(() => k.bind({ params, x, y: noStorage })).toThrow(/binding "y": .* lacks STORAGE usage/);
    expect(() => k.bind({ params: x, x, y: storage(device, 40) })).toThrow(/binding "params": .* lacks UNIFORM usage/);
  });

  it("rejects a uniform smaller than its struct, and misaligned offsets", () => {
    const { device } = createMockDevice();
    const k = axpy(device);
    const x = storage(device, 1024);
    const y = storage(device, 1024);
    const tiny = device.createBuffer({ size: 4, usage: GPUBufferUsage.UNIFORM });
    expect(() => k.bind({ params: tiny, x, y })).toThrow(/4 bytes, but its struct needs 16/);
    const params = k.createUniform("params", { n: 10, a: 2 });
    expect(() => k.bind({ params, x: { buffer: x, offset: 4 }, y })).toThrow(/offset 4 is not a multiple of 256/);
  });

  it("rejects one buffer bound writable and read-only in the same dispatch", () => {
    const { device } = createMockDevice();
    const k = axpy(device);
    const params = k.createUniform("params", { n: 10, a: 2 });
    const shared = storage(device, 1024);
    expect(() => k.bind({ params, x: { buffer: shared, offset: 0, size: 256 }, y: { buffer: shared, offset: 256, size: 256 } })).toThrow(
      /"x" \(read-only\) and "y" \(read_write\)/,
    );
  });

  it("reuse shares a bind group between kernels with the same bindings, and only those", () => {
    const { device, bindGroupsCreated } = createMockDevice();
    const k = axpy(device);
    const twice = defineKernel(device, {
      label: "axpy-twice",
      workgroupSize: 64,
      bindings: { params: { uniform: PARAMS }, x: { storage: "array<f32>" }, y: { storage: "array<f32>", access: "read_write" } },
      body: "if (index < params.n) { y[index] = y[index] + 2.0 * params.a * x[index]; }",
    });
    const bound = k.bind({ params: k.createUniform("params", { n: 4, a: 1 }), x: storage(device, 16), y: storage(device, 16) });
    const reused = twice.reuse(bound);
    expect(reused.bindGroup).toBe(bound.bindGroup);
    expect(reused.pipeline).toBe(twice.pipeline);
    expect(bindGroupsCreated).toHaveLength(1);
    const writesX = defineKernel(device, {
      label: "different",
      workgroupSize: 64,
      bindings: { params: { uniform: PARAMS }, x: { storage: "array<f32>", access: "read_write" }, y: { storage: "array<f32>", access: "read_write" } },
      body: "x[index] = 0.0;",
    });
    expect(() => writesX.reuse(bound)).toThrow(/bindings differ/);
  });
});

describe("dispatch", () => {
  it("runLinear spreads past 65535 workgroups over y; run checks the per-dimension limit", () => {
    const { device, dispatches } = createMockDevice();
    const k = axpy(device);
    const bound = k.bind({ params: k.createUniform("params", { n: 1, a: 1 }), x: storage(device, 16), y: storage(device, 16) });
    const pass = device.createCommandEncoder().beginComputePass();
    bound.runLinear(pass, 100);
    bound.runLinear(pass, (MAX_WORKGROUPS_PER_DIMENSION + 1) * 64);
    expect(dispatches).toMatchObject([
      { gridX: 2, gridY: 1, gridZ: 1 },
      { gridX: MAX_WORKGROUPS_PER_DIMENSION, gridY: 2, gridZ: 1 },
    ]);
    expect(() => bound.run(pass, MAX_WORKGROUPS_PER_DIMENSION + 1)).toThrow(/exceeds/);
  });

  it("runLinear refuses a multi-dimensional workgroup", () => {
    const { device } = createMockDevice();
    const k = defineKernel(device, { label: "k3", workgroupSize: [8, 8], bindings: { out: { storage: "array<f32>", access: "read_write" } }, body: "out[li] = 1.0;" });
    const bound = k.bind({ out: storage(device, 16) });
    const pass = device.createCommandEncoder().beginComputePass();
    expect(() => bound.runLinear(pass, 64)).toThrow(/needs a 1D workgroupSize/);
  });
});

describe("kernel modules", () => {
  const SIM = uniformStruct([["dims", "vec3u"], ["dt", "f32"]] as const);
  const prelude = kernelModule({
    label: "prelude",
    bindings: { params: { uniform: SIM } },
    wgsl: "fn cellCount() -> u32 { return params.dims.x * params.dims.y * params.dims.z; }",
  });
  const lists = kernelModule({
    label: "lists",
    uses: [prelude],
    bindings: { items: { storage: "array<u32>" } },
    wgsl: "fn item(k: u32) -> u32 { return items[min(k, cellCount() - 1u)]; }",
  });

  it("puts module bindings first, includes a module reached twice once, and binds by every name", () => {
    const { device, bindGroupsCreated } = createMockDevice();
    const k = defineKernel(device, {
      label: "uses",
      workgroupSize: 64,
      uses: [lists, prelude],
      bindings: { out: { storage: "array<u32>", access: "read_write" }, params: { uniform: SIM } },
      body: "out[index] = item(index);",
    });
    expect(k.bindingNames).toEqual(["params", "items", "out"]);
    expect(k.wgsl.match(/fn cellCount/g)).toHaveLength(1);
    expect(k.wgsl.indexOf('// module "prelude"')).toBeLessThan(k.wgsl.indexOf('// module "lists"'));
    const params = k.createUniform("params", { dims: [4, 4, 4], dt: 0.1 });
    const items = storage(device, 64);
    const out = storage(device, 64);
    k.bind({ params, items, out });
    expect(bindGroupsCreated.at(-1)).toHaveLength(3);
    // @ts-expect-error -- module bindings are required by bind's type, too.
    expect(() => k.bind({ params, out })).toThrow(/missing items/);
  });

  it("rejects a binding declared differently in two places, and modules that use themselves", () => {
    const { device } = createMockDevice();
    expect(() =>
      defineKernel(device, { label: "clash", workgroupSize: 64, uses: [lists], bindings: { items: { storage: "array<u32>", access: "read_write" } }, body: "items[0] = 1u;" }),
    ).toThrow(/binding "items" is var<storage, read> array<u32> in module "lists" but var<storage, read_write> array<u32> in the kernel/);
    const a: KernelModule = { label: "a", wgsl: "", uses: [] };
    const b: KernelModule = { label: "b", wgsl: "", uses: [a] };
    (a.uses as KernelModule[]).push(b);
    expect(() => defineKernel(device, { label: "cycle", workgroupSize: 64, uses: [a], bindings: { y: { storage: "array<f32>", access: "read_write" } }, body: "" })).toThrow(/a -> b -> a/);
  });

  it("checks module code like a preamble: no @binding, no reserved words", () => {
    const { device } = createMockDevice();
    const y = { storage: "array<f32>", access: "read_write" } as const;
    const bad = kernelModule({ label: "bad", wgsl: "@group(0) @binding(1) var<storage, read> z: array<f32>;" });
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, uses: [bad], bindings: { y }, body: "" })).toThrow(/module "bad" declares a @binding/);
    const reserved = kernelModule({ label: "reserved", wgsl: "fn active() {}" });
    expect(() => defineKernel(device, { label: "k", workgroupSize: 64, uses: [reserved], bindings: { y }, body: "" })).toThrow(/module "reserved" declares "active"/);
  });
});
