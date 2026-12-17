import { createStorageBuffer, createUniformBuffer, readBuffers, type ReadFormat } from "./buffers.js";
import type { BindingResource } from "./pipeline.js";
import type { BindingSpecs, Kernel, StorageBindingSpec, UniformBindingSpec } from "./kernel.js";
import type { UniformValue } from "./uniforms.js";
import { seededRandom } from "./poisson-reference.js";

/**
 * Checking a kernel against a CPU reference, in one call: `verifyKernel` uploads the inputs,
 * runs the kernel once, reads back every output binding, runs `reference` on host copies of
 * the same inputs, and compares element by element -- with float tolerances in ULPs, relative
 * and absolute terms, NaN/Inf awareness, and a report that names the first mismatching
 * indices. It runs wherever a GPUDevice exists: in a browser, or headless in Node through
 * `webgpu-compute-kit/node-gpu` (the same Dawn that Chrome uses).
 *
 * Validation and compile errors are part of the report rather than lost to the console: the
 * kernel's `check()` runs first, and the dispatch runs inside validation/internal/OOM error
 * scopes.
 */

export type HostArray = Float32Array | Uint32Array | Int32Array;

export { seededRandom };

/** `length` reproducible uniform floats in [min, max), for verification inputs. */
export function randomFloat32(length: number, seed: number, min = -1, max = 1): Float32Array<ArrayBuffer> {
  const random = seededRandom(seed);
  return Float32Array.from({ length }, () => min + (max - min) * random());
}

/** `length` reproducible uniform integers in [0, bound), for keys, indices and masks. */
export function randomUint32(length: number, seed: number, bound = 2 ** 32): Uint32Array<ArrayBuffer> {
  const random = seededRandom(seed);
  return Uint32Array.from({ length }, () => Math.floor(random() * bound));
}

/** A float element passes when it is within ANY of `ulps`, `rel`, `abs`. Default
 * `{ ulps: 4 }`: right for straight-line arithmetic. Kernels that sum many terms, or cancel,
 * need `abs` (the report's `maxAbs` shows the scale). Integers compare exactly unless
 * `integer` allows a difference -- for fixed-point sums whose quantized terms round
 * differently on the GPU and the CPU. */
export interface Tolerance {
  ulps?: number;
  rel?: number;
  abs?: number;
  /** Largest |gpu - expected| accepted for integer outputs. Default 0. */
  integer?: number;
}

/** Initial contents of one binding: a typed array for storage (or a scalar count, for a
 * zero-filled output; its element type is read off the binding's WGSL type), field values for
 * a uniformStruct binding, or a typed array for a plain-typed uniform. */
type InputFor<S> = S extends { uniform: { pack: (values: Readonly<Record<infer F, UniformValue>>) => ArrayBuffer } }
  ? Readonly<Record<F, UniformValue>>
  : S extends { uniform: string }
    ? HostArray
    : HostArray | number;

/** Every binding's input, by name. */
export type InputsFor<B extends BindingSpecs> = { readonly [K in keyof B]: InputFor<B[K]> };

/** The host array a storage binding's WGSL type reads back as. */
type HostArrayOf<T extends string> = T extends `${string}u32${string}` | `${string}vec${number}u${string}`
  ? Uint32Array
  : T extends `${string}i32${string}` | `${string}vec${number}i${string}`
    ? Int32Array
    : Float32Array;

/** What `reference` receives: storage bindings as host copies, typed like their input (or,
 * for a count, like the binding's WGSL type) -- mutate the read_write ones the way the kernel
 * should; uniforms exactly as given. */
export type HostBindings<B extends BindingSpecs, I extends InputsFor<B> = InputsFor<B>> = {
  [K in keyof B]: B[K] extends StorageBindingSpec ? (I[K] extends HostArray ? I[K] : HostArrayOf<B[K]["storage"]>) : I[K];
};

export type Dispatch = { count: number } | { workgroups: readonly [number, number?, number?] };

export interface VerifyKernelOptions<B extends BindingSpecs, I extends InputsFor<B> = InputsFor<B>> {
  kernel: Kernel<B>;
  inputs: I;
  /** `{ count }` for a 1D kernel's `runLinear`, or an explicit workgroup grid. */
  dispatch: Dispatch;
  /** The kernel's semantics on the CPU: mutate the read_write arrays in `data` in place. */
  reference: (data: HostBindings<B, I>) => void;
  /** Bindings to compare. Default: every read_write storage binding. */
  compare?: readonly (keyof B & string)[];
  /** One tolerance for every output, or per output name. */
  tolerance?: Tolerance | Partial<Record<keyof B & string, Tolerance>>;
  /** Mismatches listed per output in the report (default 8). */
  maxListed?: number;
}

export interface Mismatch {
  index: number;
  gpu: number;
  expected: number;
}

export interface OutputReport {
  name: string;
  format: ReadFormat;
  length: number;
  mismatches: number;
  /** The first `maxListed` mismatches, in index order. */
  first: Mismatch[];
  /** Worst errors over all elements (floats; 0 for exact integer matches). */
  maxAbs: number;
  maxRel: number;
  maxUlps: number;
  /** NaN/Inf the GPU produced where the reference had a finite value. */
  nonFinite: number;
  tolerance: Tolerance | null;
  /** The arrays compared: what the GPU wrote, and what the reference computed. */
  gpu: HostArray;
  expected: HostArray;
}

export interface VerifyReport {
  label: string;
  ok: boolean;
  /** A compile or validation error, when the kernel never ran correctly. */
  error: string | null;
  outputs: OutputReport[];
  /** Multi-line, human- and agent-readable. */
  summary(): string;
}

const DEFAULT_TOLERANCE: Tolerance = { ulps: 4 };

/** Distance in units in the last place between two f32 values (NaN-free). */
export function ulpDistance(a: number, b: number): number {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat32(0, a);
  view.setFloat32(4, b);
  // Map the sign-magnitude bit patterns onto a monotonic integer line.
  const ordered = (bits: number) => (bits < 0 ? -2147483648 - bits : bits);
  return Math.abs(ordered(view.getInt32(0)) - ordered(view.getInt32(4)));
}

function formatOf(array: HostArray): ReadFormat {
  return array instanceof Uint32Array ? "u32" : array instanceof Int32Array ? "i32" : "f32";
}

/** The host element type of a storage binding's WGSL type: the scalar it is made of. */
function formatOfType(type: string): ReadFormat {
  if (/\bf16\b|vec\dh\b/.test(type)) throw new Error(`verifyKernel: f16 storage ("${type}") isn't supported yet -- verify an f32 variant.`);
  if (/\bu32\b|vec\du\b/.test(type)) return "u32";
  if (/\bi32\b|vec\di\b/.test(type)) return "i32";
  return "f32";
}

function allocate(format: ReadFormat, length: number): HostArray {
  return format === "u32" ? new Uint32Array(length) : format === "i32" ? new Int32Array(length) : new Float32Array(length);
}

/** Element-by-element comparison of one output (exported for tests). */
export function compareArrays(name: string, gpu: HostArray, expected: HostArray, tolerance: Tolerance | null, maxListed = 8): OutputReport {
  const format = formatOf(expected);
  const report: OutputReport = { name, format, length: expected.length, mismatches: 0, first: [], maxAbs: 0, maxRel: 0, maxUlps: 0, nonFinite: 0, tolerance, gpu, expected };
  const tol = tolerance ?? DEFAULT_TOLERANCE;
  const n = Math.max(gpu.length, expected.length);
  for (let i = 0; i < n; i++) {
    const g = gpu[i]!;
    const e = expected[i]!;
    let ok: boolean;
    if (g === undefined || e === undefined) {
      ok = false;
    } else if (format !== "f32") {
      report.maxAbs = Math.max(report.maxAbs, Math.abs(g - e));
      ok = Math.abs(g - e) <= (tolerance?.integer ?? 0);
    } else if (Number.isNaN(e) || Number.isNaN(g)) {
      ok = Number.isNaN(e) && Number.isNaN(g);
      if (!ok && Number.isFinite(e)) report.nonFinite++;
    } else if (!Number.isFinite(e) || !Number.isFinite(g)) {
      ok = g === e;
      if (!ok && Number.isFinite(e)) report.nonFinite++;
    } else {
      const abs = Math.abs(g - e);
      const rel = abs / Math.max(Math.abs(e), Number.MIN_VALUE);
      const ulps = ulpDistance(g, e);
      report.maxAbs = Math.max(report.maxAbs, abs);
      if (e !== 0) report.maxRel = Math.max(report.maxRel, rel);
      report.maxUlps = Math.max(report.maxUlps, ulps);
      ok = (tol.ulps !== undefined && ulps <= tol.ulps) || (tol.rel !== undefined && rel <= tol.rel) || (tol.abs !== undefined && abs <= tol.abs);
    }
    if (!ok) {
      report.mismatches++;
      if (report.first.length < maxListed) report.first.push({ index: i, gpu: g ?? NaN, expected: e ?? NaN });
    }
  }
  return report;
}

function describeTolerance(t: Tolerance | null): string {
  const parts = Object.entries(t ?? DEFAULT_TOLERANCE)
    .filter(([k]) => k !== "integer")
    .map(([k, v]) => `${k} ${v}`);
  return parts.join(" or ");
}

function summarize(label: string, error: string | null, outputs: OutputReport[]): string {
  const ok = !error && outputs.every((o) => o.mismatches === 0);
  const lines = [`verifyKernel "${label}": ${ok ? "PASS" : "FAIL"}`];
  if (error) lines.push(`  ${error.replace(/\n/g, "\n  ")}`);
  for (const o of outputs) {
    const integer = o.format !== "f32";
    const allowed = o.tolerance?.integer ?? 0;
    const within = integer ? (allowed ? `within ${allowed}` : "exactly") : `within ${describeTolerance(o.tolerance)}`;
    const beyond = integer ? (allowed ? ` by more than ${allowed}` : "") : ` beyond ${describeTolerance(o.tolerance)}`;
    const errors = integer ? (allowed || o.mismatches ? ` -- max abs ${o.maxAbs}` : "") : ` -- max abs ${o.maxAbs.toExponential(2)}, max rel ${o.maxRel.toExponential(2)}, max ${o.maxUlps} ulps`;
    if (o.mismatches === 0) {
      lines.push(`  ${o.name} (${o.format} x ${o.length}): all match ${within}${errors}`);
      continue;
    }
    lines.push(
      `  ${o.name} (${o.format} x ${o.length}): ${o.mismatches} of ${o.length} differ${beyond}${errors}` +
        (o.nonFinite ? `; ${o.nonFinite} NaN/Inf from the GPU where the reference is finite` : ""),
    );
    for (const m of o.first) lines.push(`    [${m.index}] gpu ${m.gpu} expected ${m.expected}`);
    if (o.mismatches > o.first.length) lines.push(`    ... ${o.mismatches - o.first.length} more`);
  }
  return lines.join("\n");
}

function report(label: string, error: string | null, outputs: OutputReport[]): VerifyReport {
  return {
    label,
    ok: !error && outputs.every((o) => o.mismatches === 0),
    error,
    outputs,
    summary: () => summarize(label, error, outputs),
  };
}

/** Runs `kernel` once on `inputs` and compares its outputs to `reference`. Never throws for a
 * kernel problem (compile error, validation error, wrong numbers): that is the report. Throws
 * only for a malformed call (an input of the wrong kind, a missing one). */
export async function verifyKernel<B extends BindingSpecs, I extends InputsFor<B>>(device: GPUDevice, options: VerifyKernelOptions<B, I>): Promise<VerifyReport> {
  const { kernel } = options;
  const label = kernel.label;
  try {
    await kernel.check();
  } catch (e) {
    return report(label, (e as Error).message, []);
  }

  const names = kernel.bindingNames;
  const compare = options.compare ?? names.filter((n) => {
    const spec = kernel.bindings[n]!;
    return "storage" in spec && spec.access === "read_write";
  });
  if (compare.length === 0) throw new Error(`verifyKernel "${label}": nothing to compare -- the kernel has no read_write storage binding; pass \`compare\`.`);

  const owned: GPUBuffer[] = [];
  const host = {} as Record<string, unknown>;
  const resources = {} as Record<string, BindingResource>;
  try {
    for (const name of names) {
      const spec = kernel.bindings[name]!;
      const input = (options.inputs as Record<string, unknown>)[name];
      if (input === undefined) throw new Error(`verifyKernel "${label}": no input for binding "${name}".`);
      if ("storage" in spec) {
        const data =
          typeof input === "number" ? allocate(formatOfType((spec as StorageBindingSpec).storage), input) : (input as HostArray).slice();
        const buffer = createStorageBuffer(device, data.byteLength, 0, `${label}/verify/${name}`);
        device.queue.writeBuffer(buffer, 0, data as unknown as Uint32Array<ArrayBuffer>);
        owned.push(buffer);
        resources[name] = buffer;
        host[name] = data.slice();
      } else {
        const uniform = (spec as UniformBindingSpec).uniform;
        let bytes: ArrayBuffer;
        if (typeof uniform === "string") {
          bytes = (input as HostArray).slice().buffer as ArrayBuffer;
          host[name] = (input as HostArray).slice();
        } else {
          bytes = uniform.pack(input as Readonly<Record<string, UniformValue>>);
          host[name] = input;
        }
        const buffer = createUniformBuffer(device, bytes, `${label}/verify/${name}`);
        owned.push(buffer);
        resources[name] = buffer;
      }
    }

    // Errors from here on are the kernel's: report them.
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("internal");
    device.pushErrorScope("validation");
    let thrown: string | null = null;
    try {
      const bound = kernel.bind(resources as { [K in keyof B]: BindingResource });
      const encoder = device.createCommandEncoder({ label: `${label}/verify` });
      const pass = encoder.beginComputePass();
      if ("count" in options.dispatch) bound.runLinear(pass, options.dispatch.count);
      else bound.run(pass, ...(options.dispatch.workgroups as [number, number?, number?]));
      pass.end();
      device.queue.submit([encoder.finish()]);
    } catch (e) {
      thrown = (e as Error).message;
    }
    const scoped = await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()]);
    const gpuError = scoped.find((e) => e !== null);
    if (thrown || gpuError) return report(label, thrown ?? `GPU ${gpuError!.constructor.name}: ${gpuError!.message}`, []);

    const formats = compare.map((n) => formatOf(host[n] as HostArray));
    const reads = await Promise.all(
      compare.map((n, i) => readBuffers(device, [{ buffer: resources[n] as GPUBuffer, byteLength: (host[n] as HostArray).byteLength }], formats[i])),
    );

    options.reference(host as HostBindings<B, I>);

    const tolerance = options.tolerance;
    const perOutput = (n: string): Tolerance | null => {
      if (!tolerance) return null;
      const keys: readonly string[] = ["ulps", "rel", "abs", "integer"] satisfies (keyof Tolerance)[];
      if (Object.keys(tolerance).some((k) => keys.includes(k))) return tolerance as Tolerance;
      return (tolerance as Record<string, Tolerance>)[n] ?? null;
    };
    const outputs = compare.map((n, i) => compareArrays(n, reads[i]![0]!, host[n] as HostArray, perOutput(n), options.maxListed));
    return report(label, null, outputs);
  } finally {
    for (const b of owned) b.destroy();
  }
}

/** `verifyKernel`, throwing the summary when the kernel fails -- for tests:
 * `await expectKernel(device, {...})`. Returns the report when it passes. */
export async function expectKernel<B extends BindingSpecs, I extends InputsFor<B>>(device: GPUDevice, options: VerifyKernelOptions<B, I>): Promise<VerifyReport> {
  const result = await verifyKernel(device, options);
  if (!result.ok) throw new Error(result.summary());
  return result;
}
