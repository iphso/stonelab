// One pipeline store per device, shared by every solver and renderer: a window that moves
// (window.ts) builds a new solver of the same size, and its kernels -- whose WGSL bakes in the
// grid's dimensions -- are then already compiled. Creating pipelines synchronously stalls the
// browser's main thread for a moment each, so reuse is what keeps a window move smooth.
const stores = new WeakMap<GPUDevice, { kit: Map<string, GPUComputePipeline>; compute: Map<string, GPUComputePipeline>; render: Map<string, GPURenderPipeline> }>();

/** Pipelines built on real devices so far (each a compile: a window should build none after warm-up), and
 * the labels of the latest few. */
export const pipelineStats = { built: 0, recent: [] as string[] };
const standIns = new WeakSet<GPUDevice>();
function note(device: GPUDevice, label: string): void {
  if (standIns.has(device)) return;
  pipelineStats.built++;
  pipelineStats.recent.push(label);
  if (pipelineStats.recent.length > 64) pipelineStats.recent.shift();
}
/** A map that notes every pipeline filed in it (the kit's PipelineCache files there). */
class Noting<V> extends Map<string, V> {
  constructor(private readonly device: GPUDevice) { super(); }
  override set(key: string, value: V): this { if (!this.has(key)) note(this.device, (value as { label?: string }).label || key.replace(/\s+/g, " ").slice(0, 60)); return super.set(key, value); }
}

function store(device: GPUDevice) {
  let s = stores.get(device);
  if (!s) stores.set(device, (s = { kit: new Noting(device), compute: new Noting(device), render: new Noting(device) }));
  return s;
}

/** The map to give the kit's PipelineCache (keys already carry the grid size). */
export function sharedKitPipelines(device: GPUDevice): Map<string, GPUComputePipeline> {
  return store(device).kit;
}

/** A compute pipeline (auto layout, entry "main") for this WGSL, built once per device. */
export function computePipeline(device: GPUDevice, code: string, label: string): GPUComputePipeline {
  const s = store(device).compute;
  let p = s.get(code);
  if (!p) s.set(code, (p = device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ code, label }), entryPoint: "main" } })));
  return p;
}

/** A render pipeline built once per device for `key` (which must name everything it varies by). */
export function renderPipeline(device: GPUDevice, key: string, make: () => GPURenderPipeline): GPURenderPipeline {
  const s = store(device).render;
  let p = s.get(key);
  if (!p) s.set(key, (p = make()));
  return p;
}

// ---- pre-warming ------------------------------------------------------------------------
// A window of a size not seen before needs its kernels compiled, and built the ordinary way
// (synchronous createComputePipeline) that compile holds up the GPU's queue -- a second-long
// freeze. prewarm() runs the build against a stand-in device that records every shader and
// pipeline it asks for, compiles those on the real device with the async calls (off the
// queue), and files them in this store under the keys the build used; the real build that
// follows then finds them all here.

type Fake = Record<string | symbol, unknown>;
const noop: unknown = new Proxy(function () {}, { get: (_t, p) => (p === "then" ? undefined : noop), apply: () => noop });
// (a thunk: the real compile starts only for a pipeline the store lacks -- started for every one the build asked for,
// each window move recompiled its ~80 kernels on Dawn's workers, a 450 ms stall of the browser's GPU process)
const realOf = new WeakMap<object, () => Promise<GPUComputePipeline | GPURenderPipeline | null>>();

function standIn(real: GPUDevice): GPUDevice {
  const modules = new Map<string, GPUShaderModule>();
  const realModule = (m: Fake) => {
    const code = m.__code as string;
    let r = modules.get(code);
    if (!r) modules.set(code, (r = real.createShaderModule({ code, label: m.__label as string })));
    return r;
  };
  const realLayout = (l: unknown): GPUPipelineLayout | "auto" => {
    if (l === "auto" || !l) return "auto";
    const d = (l as Fake).__desc as { bindGroupLayouts: Fake[] };
    return real.createPipelineLayout({ bindGroupLayouts: d.bindGroupLayouts.map((b) => real.createBindGroupLayout(b.__desc as GPUBindGroupLayoutDescriptor)) });
  };
  const compute = (desc: GPUComputePipelineDescriptor) => {
    const p: Fake = { label: desc.label, getBindGroupLayout: () => ({}) };
    realOf.set(p, () => real.createComputePipelineAsync({ ...desc, layout: realLayout(desc.layout), compute: { ...desc.compute, module: realModule(desc.compute.module as unknown as Fake) } }).catch(() => null));
    return p;
  };
  const render = (desc: GPURenderPipelineDescriptor) => {
    const p: Fake = { label: desc.label, getBindGroupLayout: () => ({}) };
    realOf.set(p, () => {
      const fragment = desc.fragment && { ...desc.fragment, module: realModule(desc.fragment.module as unknown as Fake) };
      return real.createRenderPipelineAsync({ ...desc, layout: realLayout(desc.layout), vertex: { ...desc.vertex, module: realModule(desc.vertex.module as unknown as Fake) }, ...(fragment ? { fragment } : {}) }).catch(() => null);
    });
    return p;
  };
  const buffer = (d: GPUBufferDescriptor) => {
    const data = new ArrayBuffer(d.mappedAtCreation ? d.size : 0);
    return { size: d.size, usage: d.usage, label: d.label ?? "", mapState: "unmapped", destroy() {}, unmap() {}, mapAsync: async () => {}, getMappedRange: () => (data.byteLength ? data : new ArrayBuffer(d.size)) };
  };
  const texture = (d: GPUTextureDescriptor) => {
    const s = d.size as number[] | GPUExtent3DDict;
    const [w, h, l] = Array.isArray(s) ? [s[0], s[1] ?? 1, s[2] ?? 1] : [(s as GPUExtent3DDict).width, (s as GPUExtent3DDict).height ?? 1, (s as GPUExtent3DDict).depthOrArrayLayers ?? 1];
    return { width: w, height: h, depthOrArrayLayers: l, format: d.format, usage: d.usage, label: d.label ?? "", createView: () => ({}), destroy() {} };
  };
  const methods: Fake = {
    limits: real.limits,
    features: real.features,
    adapterInfo: (real as unknown as Fake).adapterInfo,
    lost: new Promise(() => {}),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone: async () => {}, copyExternalImageToTexture() {}, label: "" },
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({ __code: d.code, __label: d.label, getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => ({ __desc: d }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => ({ __desc: d }),
    createComputePipeline: compute,
    createComputePipelineAsync: async (d: GPUComputePipelineDescriptor) => compute(d),
    createRenderPipeline: render,
    createRenderPipelineAsync: async (d: GPURenderPipelineDescriptor) => render(d),
    createBuffer: buffer,
    createTexture: texture,
    createBindGroup: () => ({}),
    createSampler: () => ({}),
    createQuerySet: (d: GPUQuerySetDescriptor) => ({ type: d.type, count: d.count, destroy() {} }),
    createCommandEncoder: () => noop,
    pushErrorScope() {},
    popErrorScope: async () => null,
    addEventListener() {},
    removeEventListener() {},
    destroy() {},
  };
  const fake = new Proxy({}, { get: (_t, p) => (p in methods ? methods[p] : noop) }) as GPUDevice;
  standIns.add(fake);
  return fake;
}

/** Runs `build` against a stand-in for `device` (nothing is allocated or drawn), compiles every
 * pipeline it created on `device` asynchronously, and files them in the shared store. */
export async function prewarm(device: GPUDevice, build: (standIn: GPUDevice) => unknown): Promise<void> {
  const fake = standIn(device);
  await build(fake);
  const from = store(fake), to = store(device);
  const jobs: Promise<void>[] = [];
  const move = <P>(a: Map<string, P>, b: Map<string, P>) => {
    for (const [key, p] of a) {
      if (b.has(key)) continue;
      const r = realOf.get(p as object);
      if (r) jobs.push(r().then((real) => { if (real && !b.has(key)) b.set(key, real as P); }));
    }
  };
  move(from.kit, to.kit);
  move(from.compute, to.compute);
  move(from.render, to.render);
  await Promise.all(jobs);
}
