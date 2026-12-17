import type { BoundKernel, PipelineCache } from "./pipeline.js";

/**
 * Two-dimensional complex FFTs of square power-of-two images in a storage buffer, in place:
 * a pass over the rows, then one over the columns, each a radix-2 Stockham transform (the
 * self-sorting form: no bit-reversal pass, output in natural order) of one line per
 * workgroup in workgroup memory (Govindaraju et al. 2008, "High Performance Discrete Fourier
 * Transforms on Graphics Processors").
 *
 * Layout: `layers` images of size x size elements, row-major, one after another. An element
 * is one complex number (vec2f: re, im) or two (vec4f: (re, im) and (re, im), transformed
 * together with the same twiddles -- two real-valued results from one transform, by packing
 * one signal's spectrum as the real part and the other's as the imaginary).
 *
 * Forward: X[k] = sum_n x[n] e^(-2 pi i k n / N); inverse: the + sign. Neither is scaled
 * unless `scale` says so (applied in the column pass), so an inverse transform evaluates a
 * Fourier sum as written: a spectrum of wave amplitudes in, the surface out.
 */
export interface FftOptions {
  /** Width and height (a power of two, 2 to 1024; vec4f elements up to 512). */
  size: number;
  /** Images in the buffer. Default 1. */
  layers?: number;
  /** Default vec2f. */
  element?: "vec2f" | "vec4f";
  /** Default false (forward). */
  inverse?: boolean;
  /** Multiplies the result. Default 1. */
  scale?: number;
}

const MAX_THREADS = 256;

function check(o: FftOptions): void {
  const n = o.size;
  if (!Number.isInteger(n) || n < 2 || (n & (n - 1)) !== 0) throw new Error(`FFT size must be a power of two >= 2, got ${n}`);
  const limit = (o.element ?? "vec2f") === "vec4f" ? 512 : 1024;
  if (n > limit) throw new Error(`FFT size ${n} exceeds ${limit} for ${o.element ?? "vec2f"} elements (workgroup memory)`);
}

/** WGSL for one pass of the 2D FFT: along rows ("rows": workgroup (row, layer)) or columns
 * ("columns": workgroup (column, layer)). Binding 0: `data: array<vec2f | vec4f>`, read_write.
 * Dispatch (size, layers) workgroups. */
export function fftSource(options: FftOptions, axis: "rows" | "columns"): string {
  check(options);
  const n = options.size;
  const half = n / 2;
  const threads = Math.min(half, MAX_THREADS);
  const T = options.element ?? "vec2f";
  const sign = options.inverse ? "1.0" : "-1.0";
  const scale = axis === "columns" && options.scale !== undefined && options.scale !== 1 ? options.scale : null;
  // Element index of position i along the line.
  const index = axis === "rows" ? `base + i` : `base + i * ${n}u`;
  const baseExpr = axis === "rows" ? `layer * ${n * n}u + line * ${n}u` : `layer * ${n * n}u + line`;
  // Complex multiply of the element by the twiddle w: one complex number, or two sharing w.
  const twiddle =
    T === "vec2f"
      ? `fn twiddle(v: vec2f, w: vec2f) -> vec2f { return vec2f(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x); }`
      : `fn twiddle(v: vec4f, w: vec2f) -> vec4f {
  return vec4f(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x, v.z * w.x - v.w * w.y, v.z * w.y + v.w * w.x);
}`;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> data: array<${T}>;
var<workgroup> lineA: array<${T}, ${n}>;
var<workgroup> lineB: array<${T}, ${n}>;
${twiddle}

@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let line = wid.x;
  let layer = wid.y;
  let base = ${baseExpr};
  for (var i = li; i < ${n}u; i = i + ${threads}u) { lineA[i] = data[${index}]; }
  workgroupBarrier();
  // Stage by stage, sub-transforms of span ns are combined into ones of 2 ns, ping-ponging
  // between the two lines (an even number of stages ends in lineA, an odd one in lineB).
  var ns = 1u;
  var fromA = true;
  loop {
    if (ns >= ${n}u) { break; }
    for (var j = li; j < ${half}u; j = j + ${threads}u) {
      let k = j % ns;
      let angle = ${sign} * 3.14159265358979 * f32(k) / f32(ns);
      let w = vec2f(cos(angle), sin(angle));
      let out = (j / ns) * ns * 2u + k;
      if (fromA) {
        let v0 = lineA[j];
        let v1 = twiddle(lineA[j + ${half}u], w);
        lineB[out] = v0 + v1;
        lineB[out + ns] = v0 - v1;
      } else {
        let v0 = lineB[j];
        let v1 = twiddle(lineB[j + ${half}u], w);
        lineA[out] = v0 + v1;
        lineA[out + ns] = v0 - v1;
      }
    }
    workgroupBarrier();
    ns = ns * 2u;
    fromA = !fromA;
  }
  for (var i = li; i < ${n}u; i = i + ${threads}u) {
    let v = select(lineB[i], lineA[i], fromA);
    data[${index}] = v${scale !== null ? ` * ${scale.toPrecision(9)}` : ""};
  }
}
`;
}

/** A 2D FFT over one buffer: two dispatches (rows, then columns), in place. */
export class Fft2D {
  private readonly rows: BoundKernel;
  private readonly columns: BoundKernel;
  readonly options: Readonly<FftOptions>;

  constructor(private readonly pipelines: PipelineCache, buffer: GPUBuffer | GPUBufferBinding, options: FftOptions, label = "fft") {
    check(options);
    this.options = { ...options };
    const key = `${label} ${options.size} ${options.element ?? "vec2f"} ${options.inverse ? "inverse" : "forward"} x${options.layers ?? 1} s${options.scale ?? 1}`;
    this.rows = pipelines.bind(pipelines.getPipeline(`${key} rows`, fftSource(options, "rows")), [buffer], `${label} rows`);
    this.columns = pipelines.bind(pipelines.getPipeline(`${key} columns`, fftSource(options, "columns")), [buffer], `${label} columns`);
  }

  /** Records the transform. Rows and columns are separate dispatches, so the columns see the
   * rows' results (a compute pass orders storage writes between dispatches). */
  encode(pass: GPUComputePassEncoder): void {
    const layers = this.options.layers ?? 1;
    this.pipelines.run(pass, this.rows, this.options.size, layers);
    this.pipelines.run(pass, this.columns, this.options.size, layers);
  }
}
