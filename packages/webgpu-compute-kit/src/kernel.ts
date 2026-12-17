import type { BindingResource, BoundKernel } from "./pipeline.js";
import { computeDispatchGrid, MAX_WORKGROUPS_PER_DIMENSION } from "./dispatch.js";
import { createUniformBuffer } from "./buffers.js";
import type { UniformStructLayout, UniformValue } from "./uniforms.js";

/**
 * Kernels declared as data. A `KernelSpec` names every binding with its WGSL type and access
 * mode; `defineKernel` generates the binding declarations and the entry point, and builds an
 * explicit bind group layout from the same list. What that removes, compared with
 * `PipelineCache.getPipeline` + `bind` (positional buffers against `layout: "auto"`):
 *
 * - Bindings are passed by name (`bind({ x, y })`), checked at bind time: a missing or
 *   unknown name, a buffer without STORAGE/UNIFORM usage, a uniform smaller than its struct,
 *   a misaligned offset, or one buffer bound writable and read-only in the same dispatch each
 *   throw a message naming the kernel and binding -- instead of an asynchronous validation
 *   error and a dispatch that silently does nothing.
 * - The layout is the spec, not whatever the compiler saw used: a binding the body never
 *   reads stays in the layout (auto layouts drop it, and then reject the bind group), and two
 *   kernels with the same bindings share bind groups (`reuse`).
 * - Pipelines are cached by their full generated WGSL, so a cached pipeline can never belong
 *   to different code.
 * - Binding names and the body's declarations are checked against WGSL's reserved words
 *   (`active`, `filter`, `target`, ... -- the class of bug that hid Ember's render).
 */

export type StorageAccess = "read" | "read_write";

export interface StorageBindingSpec {
  /** The WGSL type, e.g. "array<f32>", "array<vec4f>", "array<atomic<u32>>". */
  storage: string;
  /** Default "read". */
  access?: StorageAccess;
}

export interface UniformBindingSpec {
  /** A `uniformStruct` layout (its struct is declared for you, and `createUniform` packs it),
   * or a plain WGSL type such as "vec4f". */
  uniform: UniformStructLayout<string> | string;
  /** The generated struct's name (layouts only). Default: the binding name, capitalized. */
  structName?: string;
}

export type BindingSpec = StorageBindingSpec | UniformBindingSpec;
export type BindingSpecs = Readonly<Record<string, BindingSpec>>;

/**
 * Reusable WGSL that needs bindings of its own -- a shared params block with the helpers that
 * read it, a bucket list, a sampling routine over a grid. A kernel lists the modules it
 * `uses`; their bindings join the kernel's by name (the module's first, in `uses` order) and
 * their WGSL goes before the kernel's preamble. A binding two modules both declare, or a
 * module and the kernel, is one binding when the declarations agree and an error otherwise;
 * a module reached twice (directly and through another module) is included once.
 * Make one with `kernelModule`, which carries the bindings' types into `bind`.
 */
export interface KernelModule<B extends BindingSpecs = BindingSpecs> {
  /** Names the module in error locations ("module "tide prelude" line 4"). */
  label: string;
  bindings?: B;
  /** Helper functions, constants, structs, workgroup variables. No `@binding`s. */
  wgsl: string;
  /** Modules this one needs, included before it. */
  uses?: readonly KernelModule<BindingSpecs>[];
}

type UnionToIntersection<U> = (U extends unknown ? (u: U) => void : never) extends (i: infer I) => void ? I : never;
/** Every binding of a list of modules (each module's type already includes its own `uses`). */
export type ModuleBindings<U extends readonly KernelModule<BindingSpecs>[]> = [U[number]] extends [never]
  ? {}
  : UnionToIntersection<U[number] extends infer M ? (M extends KernelModule<infer MB> ? MB : never) : never>;

/** Declares a module; its type includes the bindings of the modules it uses. */
export function kernelModule<const B extends BindingSpecs = {}, const U extends readonly KernelModule<BindingSpecs>[] = []>(
  module: KernelModule<B> & { uses?: U },
): KernelModule<B & ModuleBindings<U>> {
  return module as KernelModule<B & ModuleBindings<U>>;
}

export interface KernelSpec<B extends BindingSpecs = BindingSpecs, U extends readonly KernelModule<BindingSpecs>[] = readonly KernelModule<BindingSpecs>[]> {
  /** Names the kernel in errors, labels and reports. */
  label: string;
  /** `@workgroup_size`: one number (1D) or [x, y, z]. `runLinear` needs a 1D size. */
  workgroupSize: number | readonly [number, number?, number?];
  /** Bound at group 0 in declaration order: the first key is binding 0. */
  bindings: B;
  /**
   * The entry point's statements. In scope: `gid`, `lid`, `wid`, `nwg` (vec3u builtins:
   * global/local invocation id, workgroup id, number of workgroups), `li` (local invocation
   * index) and `index` (u32: `gid.x + gid.y * nwg.x * WORKGROUP_SIZE.x`, the element index
   * of a `runLinear` dispatch). The body is its own block, so it may shadow any of them, and
   * it may `return` early. Bounds-check `index` yourself: a linear dispatch rounds up.
   */
  body: string;
  /** WGSL placed before the entry point: helper functions, constants, structs, workgroup
   * variables. Must not declare `@binding`s (declare them in `bindings`). */
  preamble?: string;
  /** `enable` directives, e.g. ["f16"] -- the device must have the matching feature. */
  enable?: readonly string[];
  /** Modules whose bindings and WGSL this kernel includes (see `KernelModule`). */
  uses?: U;
}

/** WGSL's reserved words (https://www.w3.org/TR/WGSL/#reserved-words) plus its keywords: none
 * may name a binding, function or variable, and the shader fails to compile -- in a way that,
 * without `check()`, only shows up as a pipeline that never runs. */
const WGSL_RESERVED = new Set(
  (
    "NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class " +
    "co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval " +
    "constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export " +
    "extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl " +
    "implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut " +
    "mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of " +
    "operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub " +
    "public readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth " +
    "snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type " +
    "typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with " +
    "writeonly yield " +
    // Keywords.
    "alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let " +
    "loop override requires return struct switch true var while"
  ).split(" "),
);

const IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]*$/;

function checkIdentifier(label: string, what: string, name: string): void {
  if (!IDENTIFIER.test(name) || name.startsWith("__")) {
    throw new Error(`defineKernel "${label}": ${what} "${name}" is not a valid WGSL identifier.`);
  }
  if (WGSL_RESERVED.has(name)) {
    throw new Error(`defineKernel "${label}": ${what} "${name}" is a WGSL reserved word -- the shader would not compile. Rename it.`);
  }
}

/** Names the user's WGSL declares (fn, let, var, const, override, struct, alias, params of fn
 * signatures are not scanned) -- checked against the reserved words up front. */
function checkDeclarations(label: string, where: string, wgsl: string): void {
  for (const m of wgsl.matchAll(/\b(?:fn|let|var(?:<[^>]*>)?|const|override|struct|alias)\s+([A-Za-z_][A-Za-z0-9_]*)/g)) {
    if (WGSL_RESERVED.has(m[1]!)) {
      throw new Error(`defineKernel "${label}": the ${where} declares "${m[1]}", a WGSL reserved word -- the shader would not compile. Rename it.`);
    }
  }
}

function isStorage(spec: BindingSpec): spec is StorageBindingSpec {
  return "storage" in spec;
}

function isWritable(spec: BindingSpec): boolean {
  return isStorage(spec) && spec.access === "read_write";
}

function structNameOf(name: string, spec: UniformBindingSpec): string {
  return spec.structName ?? name[0]!.toUpperCase() + name.slice(1);
}

/** Byte stride of a runtime-sized storage array's element, for the few element types it can
 * be read off directly (scalars, vectors, atomics); null when unknown (e.g. a struct). */
function arrayElementBytes(type: string): number | null {
  const m = /^array<\s*(.+)\s*>$/.exec(type.replace(/\s+/g, ""));
  if (!m) return null;
  const element = m[1]!;
  if (/^(atomic<(u32|i32)>|f32|u32|i32)$/.test(element)) return 4;
  if (element === "f16") return 2;
  const vec = /^vec([234])(?:<(f32|u32|i32|f16)>|([fuih]))$/.exec(element);
  if (vec) {
    const n = Number(vec[1]);
    const half = vec[2] === "f16" || vec[3] === "h";
    const scalar = half ? 2 : 4;
    return (n === 3 ? 4 : n) * scalar;
  }
  return null;
}

/** Where a module's WGSL sits in the generated shader (1-based lines, end exclusive). */
interface ModuleSpan {
  label: string;
  start: number;
  end: number;
}

/** A spec's modules, dependencies first, each once (by label and code). */
function resolveModules(spec: KernelSpec<BindingSpecs>): KernelModule<BindingSpecs>[] {
  const order: KernelModule<BindingSpecs>[] = [];
  const seen = new Map<string, string>();
  const visit = (m: KernelModule<BindingSpecs>, path: readonly string[]) => {
    if (path.includes(m.label)) throw new Error(`defineKernel "${spec.label}": module "${m.label}" uses itself (${[...path, m.label].join(" -> ")}).`);
    const code = seen.get(m.label);
    if (code !== undefined) {
      if (code !== m.wgsl) throw new Error(`defineKernel "${spec.label}": two different modules are labelled "${m.label}".`);
      return;
    }
    for (const dep of m.uses ?? []) visit(dep, [...path, m.label]);
    seen.set(m.label, m.wgsl);
    order.push(m);
  };
  for (const m of spec.uses ?? []) visit(m, []);
  return order;
}

function sameBinding(a: BindingSpec, b: BindingSpec): boolean {
  if (isStorage(a) || isStorage(b)) {
    return isStorage(a) && isStorage(b) && a.storage.replace(/\s+/g, "") === b.storage.replace(/\s+/g, "") && (a.access ?? "read") === (b.access ?? "read");
  }
  return a.uniform === b.uniform && a.structName === b.structName;
}

const describeBinding = (b: BindingSpec) => (isStorage(b) ? `var<storage, ${b.access ?? "read"}> ${b.storage}` : `uniform ${typeof b.uniform === "string" ? b.uniform : "struct"}`);

/** Modules' bindings (in module order), then the kernel's own; a name declared twice must agree. */
function mergeBindings(spec: KernelSpec<BindingSpecs>, modules: readonly KernelModule<BindingSpecs>[]): Record<string, BindingSpec> {
  const merged: Record<string, BindingSpec> = {};
  const from: Record<string, string> = {};
  const sources: [string, BindingSpecs][] = [...modules.map((m) => [`module "${m.label}"`, m.bindings ?? {}] as [string, BindingSpecs]), ["the kernel", spec.bindings]];
  for (const [where, bindings] of sources) {
    for (const [name, b] of Object.entries(bindings)) {
      const prior = merged[name];
      if (prior && !sameBinding(prior, b)) {
        throw new Error(`defineKernel "${spec.label}": binding "${name}" is ${describeBinding(prior)} in ${from[name]} but ${describeBinding(b)} in ${where}.`);
      }
      if (!prior) {
        merged[name] = b;
        from[name] = where;
      }
    }
  }
  return merged;
}

/** The WGSL a spec generates, with the line where the body starts (for error locations).
 * `spec.bindings` here is already merged with the modules'. */
function generate(
  spec: KernelSpec<BindingSpecs>,
  modules: readonly KernelModule<BindingSpecs>[],
  size: [number, number, number],
): { wgsl: string; bodyLine: number; preambleLine: number | null; moduleSpans: ModuleSpan[] } {
  const lines: string[] = [];
  for (const e of spec.enable ?? []) lines.push(`enable ${e};`);
  lines.push(`// kernel "${spec.label}" (generated by defineKernel)`);
  Object.entries(spec.bindings).forEach(([name, b], i) => {
    if (isStorage(b)) {
      lines.push(`@group(0) @binding(${i}) var<storage, ${b.access ?? "read"}> ${name}: ${b.storage};`);
    } else if (typeof b.uniform === "string") {
      lines.push(`@group(0) @binding(${i}) var<uniform> ${name}: ${b.uniform};`);
    } else {
      const struct = structNameOf(name, b);
      lines.push(b.uniform.wgsl(struct).trimEnd());
      lines.push(`@group(0) @binding(${i}) var<uniform> ${name}: ${struct};`);
    }
  });
  lines.push(`const WORKGROUP_SIZE = vec3u(${size[0]}u, ${size[1]}u, ${size[2]}u);`);
  const lineCount = () => lines.join("\n").split("\n").length;
  const moduleSpans: ModuleSpan[] = [];
  for (const m of modules) {
    if (!m.wgsl.trim()) continue;
    lines.push(`// module "${m.label}"`);
    const start = lineCount() + 1;
    lines.push(m.wgsl.trim());
    moduleSpans.push({ label: m.label, start, end: lineCount() + 1 });
  }
  const preambleLine = spec.preamble?.trim() ? lineCount() + 1 : null;
  if (spec.preamble?.trim()) lines.push(spec.preamble.trim());
  lines.push(
    `@compute @workgroup_size(${size.join(", ")})`,
    "fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {",
    `  let index = gid.x + gid.y * nwg.x * ${size[0]}u;`,
    "  {",
  );
  const bodyLine = lineCount() + 1;
  lines.push(spec.body.replace(/\s+$/, ""), "  }", "}", "");
  return { wgsl: lines.join("\n"), bodyLine, preambleLine, moduleSpans };
}

function workgroupSize3(spec: KernelSpec<BindingSpecs>): [number, number, number] {
  const raw = typeof spec.workgroupSize === "number" ? [spec.workgroupSize] : spec.workgroupSize;
  const size: [number, number, number] = [raw[0] ?? 1, raw[1] ?? 1, raw[2] ?? 1];
  if (size.some((s) => !Number.isInteger(s) || s < 1)) throw new Error(`defineKernel "${spec.label}": workgroupSize must be positive integers, got [${size}].`);
  return size;
}

/** The WGSL `defineKernel` generates for `spec`, without a device -- for inspection and tests.
 * (It doesn't run defineKernel's name checks.) */
export function kernelWgsl(spec: KernelSpec<BindingSpecs>): string {
  const modules = resolveModules(spec);
  return generate({ ...spec, bindings: mergeBindings(spec, modules) }, modules, workgroupSize3(spec)).wgsl;
}

/** Pipelines per device, keyed by entry point + full WGSL: identical code shares a pipeline,
 * and a key can never point at different code. */
const PIPELINES = new WeakMap<GPUDevice, Map<string, GPUComputePipeline>>();

/** A `BoundKernel` (so `PipelineCache.run`/`runIndirect` accept it) that can also dispatch
 * itself. */
export interface BoundSpecKernel extends BoundKernel {
  readonly kernel: Kernel<BindingSpecs>;
  /** Dispatches an explicit workgroup grid. */
  run(pass: GPUComputePassEncoder, gridX: number, gridY?: number, gridZ?: number): void;
  /** Dispatches enough workgroups for `count` invocations of a 1D kernel, spread over x then y
   * past 65535 workgroups -- `index` in the body folds both back. */
  runLinear(pass: GPUComputePassEncoder, count: number): void;
}

type UniformFields<S> = S extends { uniform: UniformStructLayout<infer F> } ? Readonly<Record<F, UniformValue>> : never;
type StructUniformNames<B extends BindingSpecs> = { [K in keyof B]: B[K] extends { uniform: UniformStructLayout<string> } ? K : never }[keyof B] & string;

export class Kernel<B extends BindingSpecs> {
  readonly label: string;
  readonly bindings: B;
  /** Binding names in binding-number order. */
  readonly bindingNames: readonly (keyof B & string)[];
  readonly workgroupSize: readonly [number, number, number];
  /** The full generated shader -- what to read when an error names a line. */
  readonly wgsl: string;
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipeline: GPUComputePipeline;
  /** Line of `wgsl` where the body's first line sits. */
  private readonly bodyLine: number;
  /** Line of `wgsl` where the preamble starts, if there is one. */
  private readonly preambleLine: number | null;
  private readonly moduleSpans: readonly ModuleSpan[];
  private readonly module: GPUShaderModule;
  /** The compile/creation problems, formatted -- null when the kernel is valid. */
  private readonly problems: Promise<string | null>;
  /** Whether anyone awaited `check()` (then the console fallback stays quiet). */
  private checked = false;
  /** Layout identity: equal for kernels whose bind groups are interchangeable. */
  private readonly signature: string;

  constructor(
    private readonly device: GPUDevice,
    kernelSpec: KernelSpec<BindingSpecs>,
  ) {
    const { label } = kernelSpec;
    const size = workgroupSize3(kernelSpec);
    const modules = resolveModules(kernelSpec);
    const spec = { ...kernelSpec, bindings: mergeBindings(kernelSpec, modules) };
    const names = Object.keys(spec.bindings);
    if (names.length === 0) throw new Error(`defineKernel "${label}": a kernel needs at least one binding.`);
    for (const name of names) checkIdentifier(label, "binding name", name);
    for (const [where, src] of [["body", spec.body], ["preamble", spec.preamble ?? ""], ...modules.map((m) => [`module "${m.label}"`, m.wgsl] as const)] as const) {
      if (/@binding\s*\(/.test(src)) throw new Error(`defineKernel "${label}": the ${where} declares a @binding -- declare every binding in \`bindings\` instead.`);
      checkDeclarations(label, where, src);
    }
    for (const [name, b] of Object.entries(spec.bindings)) {
      if (!isStorage(b) && typeof b.uniform !== "string") checkIdentifier(label, `struct name of "${name}"`, structNameOf(name, b));
    }

    this.label = label;
    this.bindings = spec.bindings as unknown as B;
    this.bindingNames = names as (keyof B & string)[];
    this.workgroupSize = size;
    const { wgsl, bodyLine, preambleLine, moduleSpans } = generate(spec, modules, size);
    this.wgsl = wgsl;
    this.bodyLine = bodyLine;
    this.preambleLine = preambleLine;
    this.moduleSpans = moduleSpans;
    this.signature = JSON.stringify(
      Object.values(spec.bindings).map((b) => (isStorage(b) ? `${b.access ?? "read"}` : `uniform:${typeof b.uniform === "string" ? 0 : b.uniform.byteSize}`)),
    );

    device.pushErrorScope("validation");
    this.bindGroupLayout = device.createBindGroupLayout({
      label: `${label}/layout`,
      entries: Object.values(spec.bindings).map((b, binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: isStorage(b)
          ? { type: b.access === "read_write" ? "storage" : "read-only-storage" }
          : { type: "uniform", minBindingSize: typeof b.uniform === "string" ? 0 : b.uniform.byteSize },
      })),
    });
    this.module = device.createShaderModule({ label, code: wgsl });
    let pipelines = PIPELINES.get(device);
    if (!pipelines) PIPELINES.set(device, (pipelines = new Map()));
    // Layouts with the same entries are interchangeable, so the code alone keys the pipeline.
    const key = `${this.signature}\n${wgsl}`;
    let pipeline = pipelines.get(key);
    if (!pipeline) {
      pipeline = device.createComputePipeline({
        label,
        layout: device.createPipelineLayout({ label: `${label}/pipeline-layout`, bindGroupLayouts: [this.bindGroupLayout] }),
        compute: { module: this.module, entryPoint: "main" },
      });
      pipelines.set(key, pipeline);
    }
    this.pipeline = pipeline;
    this.problems = this.diagnose(device.popErrorScope());
    // The error scope captured any creation error, so it no longer reaches the device's
    // uncapturederror handler: log it for callers that never `check()`.
    void this.problems.then((problem) => {
      if (problem && !this.checked) console.error(`[webgpu-compute-kit] ${problem}`);
    });
  }

  /** Resolves once the shader and pipeline are known valid; rejects with the compiler's
   * messages, each located in the body or preamble and quoting the offending line. Await it
   * at startup, or let `verifyKernel` do it. */
  async check(): Promise<void> {
    this.checked = true;
    const problem = await this.problems;
    if (problem) throw new Error(problem);
  }

  /** Where generated line `n` (1-based) came from, for error messages. */
  private locate(n: number): string {
    const lines = this.wgsl.split("\n");
    // The body is followed by "  }" (line bodyEnd), "}" and a final empty line.
    const bodyEnd = lines.length - 2;
    if (n >= this.bodyLine && n < bodyEnd) return `body line ${n - this.bodyLine + 1}`;
    // A missing ';' on the body's last line is reported at the generated closing brace.
    if (n === bodyEnd && bodyEnd > this.bodyLine) return `end of body (after body line ${bodyEnd - this.bodyLine})`;
    if (this.preambleLine !== null && n >= this.preambleLine && n < this.bodyLine - 4) return `preamble line ${n - this.preambleLine + 1}`;
    const span = this.moduleSpans.find((m) => n >= m.start && n < m.end);
    if (span) return `module "${span.label}" line ${n - span.start + 1}`;
    return `generated line ${n}`;
  }

  private async diagnose(creationError: Promise<GPUError | null>): Promise<string | null> {
    const [info, error] = await Promise.all([this.module.getCompilationInfo(), creationError]);
    const lines = this.wgsl.split("\n");
    const bodyEnd = lines.length - 2;
    const messages = info.messages
      .filter((m) => m.type === "error")
      .map((m) => {
        // Quote the line the problem is on: for the end of the body, the body's last line.
        const quoted = m.lineNum === bodyEnd && bodyEnd > this.bodyLine ? bodyEnd - 1 : m.lineNum;
        return `  ${this.locate(m.lineNum)}, column ${m.linePos}: ${m.message}\n    | ${lines[quoted - 1]?.trim() ?? ""}`;
      });
    if (messages.length > 0) return `kernel "${this.label}" failed to compile:\n${messages.join("\n")}\n(the full shader is kernel.wgsl)`;
    if (error) return `kernel "${this.label}" is invalid: ${error.message}`;
    return null;
  }

  /** Builds the bind group, by binding name. Throws (naming the kernel and binding) on a
   * missing or unknown name, a buffer lacking the usage its binding needs, a uniform smaller
   * than its struct, a misaligned offset, or a buffer bound writable alongside any other
   * binding of it (WebGPU rejects that even for disjoint ranges). */
  bind(resources: { readonly [K in keyof B]: BindingResource }, label?: string): BoundSpecKernel {
    const given = Object.keys(resources);
    const missing = this.bindingNames.filter((n) => !(n in resources));
    const unknown = given.filter((n) => !(n in this.bindings));
    if (missing.length || unknown.length) {
      throw new Error(
        `kernel "${this.label}".bind: ` +
          [missing.length ? `missing ${missing.join(", ")}` : "", unknown.length ? `unknown ${unknown.join(", ")}` : ""].filter(Boolean).join("; ") +
          ` (expects ${this.bindingNames.join(", ")}).`,
      );
    }
    const storageAlign = this.device.limits?.minStorageBufferOffsetAlignment ?? 256;
    const uniformAlign = this.device.limits?.minUniformBufferOffsetAlignment ?? 256;
    const uses = new Map<GPUBuffer, { name: string; writable: boolean }[]>();
    const entries = this.bindingNames.map((name, binding): GPUBindGroupEntry => {
      const spec = this.bindings[name]!;
      const resource: BindingResource = resources[name];
      const buffer: GPUBuffer = "buffer" in resource ? resource.buffer : resource;
      const offset = "buffer" in resource ? (resource.offset ?? 0) : 0;
      const size = "buffer" in resource && resource.size !== undefined ? resource.size : buffer.size - offset;
      const where = `kernel "${this.label}" binding "${name}"`;
      const which = buffer.label ? `buffer "${buffer.label}"` : "the buffer";
      if (isStorage(spec)) {
        if (!(buffer.usage & GPUBufferUsage.STORAGE)) throw new Error(`${where}: ${which} lacks STORAGE usage.`);
        if (offset % storageAlign !== 0) throw new Error(`${where}: offset ${offset} is not a multiple of ${storageAlign} (minStorageBufferOffsetAlignment).`);
        const element = arrayElementBytes(spec.storage);
        if (element !== null && size < element) throw new Error(`${where}: ${size} bytes can't hold one ${spec.storage} element (${element} bytes).`);
      } else {
        if (!(buffer.usage & GPUBufferUsage.UNIFORM)) throw new Error(`${where}: ${which} lacks UNIFORM usage.`);
        if (offset % uniformAlign !== 0) throw new Error(`${where}: offset ${offset} is not a multiple of ${uniformAlign} (minUniformBufferOffsetAlignment).`);
        if (typeof spec.uniform !== "string" && size < spec.uniform.byteSize) {
          throw new Error(`${where}: ${size} bytes, but its struct needs ${spec.uniform.byteSize} (use kernel.createUniform).`);
        }
      }
      const list = uses.get(buffer) ?? [];
      list.push({ name, writable: isWritable(spec) });
      uses.set(buffer, list);
      return { binding, resource: "buffer" in resource ? resource : { buffer } };
    });
    for (const list of uses.values()) {
      if (list.length > 1 && list.some((u) => u.writable) && list.some((u) => !u.writable)) {
        throw new Error(
          `kernel "${this.label}".bind: one buffer is bound as ${list.map((u) => `"${u.name}" (${u.writable ? "read_write" : "read-only"})`).join(" and ")}. ` +
            "WebGPU forbids a writable binding alongside any other binding of the same buffer, even at disjoint ranges -- use separate buffers.",
        );
      }
    }
    const bindGroup = this.device.createBindGroup({ label: label ?? this.label, layout: this.bindGroupLayout, entries });
    return this.bound(bindGroup, label ?? this.label);
  }

  /** `bound`'s bind group (made by another kernel with the same bindings: same order, access
   * and uniform sizes), dispatched with this kernel's pipeline -- e.g. a chain of passes over
   * one set of buffers, without rebuilding the bind group per kernel. */
  reuse(bound: BoundSpecKernel): BoundSpecKernel {
    const other = bound.kernel as unknown as Kernel<BindingSpecs>;
    if (other.signature !== this.signature) {
      throw new Error(`kernel "${this.label}".reuse: "${other.label}"'s bindings differ (${other.signature} vs ${this.signature}).`);
    }
    return this.bound(bound.bindGroup, bound.label);
  }

  /** A uniform buffer for struct binding `name`, packed from `values` (every field required). */
  createUniform<N extends StructUniformNames<B>>(name: N, values: UniformFields<B[N]>): GPUBuffer {
    const spec = this.bindings[name];
    if (!spec || isStorage(spec) || typeof spec.uniform === "string") {
      throw new Error(`kernel "${this.label}".createUniform: "${name}" is not a uniformStruct binding.`);
    }
    return createUniformBuffer(this.device, spec.uniform.pack(values as Readonly<Record<string, UniformValue>>), `${this.label}/${name}`);
  }

  /** Workgroups `runLinear` dispatches for `count` invocations. */
  linearGrid(count: number): { x: number; y: number } {
    if (this.workgroupSize[1] !== 1 || this.workgroupSize[2] !== 1) {
      throw new Error(`kernel "${this.label}": runLinear needs a 1D workgroupSize, not [${this.workgroupSize}] -- use run with an explicit grid.`);
    }
    const groups = Math.max(1, Math.ceil(count / this.workgroupSize[0]));
    const grid = computeDispatchGrid(groups);
    if (!grid) throw new Error(`kernel "${this.label}": ${count} invocations need ${groups} workgroups, beyond a 65535 x 65535 grid.`);
    return grid;
  }

  private bound(bindGroup: GPUBindGroup, label: string): BoundSpecKernel {
    const kernel = this;
    return {
      kernel: kernel as unknown as Kernel<BindingSpecs>,
      pipeline: this.pipeline,
      bindGroup,
      label,
      run(pass, gridX, gridY = 1, gridZ = 1) {
        if ([gridX, gridY, gridZ].some((g) => g > MAX_WORKGROUPS_PER_DIMENSION)) {
          throw new Error(`kernel "${kernel.label}": ${gridX}x${gridY}x${gridZ} workgroups exceeds the ${MAX_WORKGROUPS_PER_DIMENSION}-per-dimension limit.`);
        }
        pass.setPipeline(kernel.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.max(1, gridX), Math.max(1, gridY), Math.max(1, gridZ));
      },
      runLinear(pass, count) {
        const grid = kernel.linearGrid(count);
        this.run(pass, grid.x, grid.y);
      },
    };
  }
}

/** Declares a kernel: see `KernelSpec`, and the module comment for what it checks. Creation is
 * synchronous; `await kernel.check()` (or `verifyKernel`) surfaces compile errors with the
 * body line they're on. */
export function defineKernel<const B extends BindingSpecs, const U extends readonly KernelModule<BindingSpecs>[] = []>(
  device: GPUDevice,
  spec: KernelSpec<B, U>,
): Kernel<B & ModuleBindings<U>> {
  return new Kernel(device, spec as KernelSpec<BindingSpecs>);
}
