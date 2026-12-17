import { uniformStruct } from "./uniforms.js";
import { kernelModule, type KernelSpec } from "./kernel.js";

/**
 * Integer-only quantized inference kernels: int8 activations x int8 weights, i32
 * accumulation, integer requantization back to int8. No float appears in any kernel, so two
 * GPUs that run the same kernel on the same bytes produce the same bytes -- which is what
 * Loom needs to share generated chunks between peers as a CRDT. The float work (choosing
 * scales, quantizing weights, building activation tables) happens once on the CPU and is
 * part of the model artifact; its outputs are what peers must agree on (hash them).
 *
 * The kit stays graph-agnostic: these are `defineKernel` specs plus the CPU helpers that
 * prepare their inputs and the CPU references they are verified against. A consumer owns
 * the model format and the dispatch loop.
 *
 * CONVENTIONS. A second implementation (another peer, another language) must reproduce
 * these exactly; every rounding is spelled out.
 *
 *  Q1  Symmetric int8, zero point 0: real = q * scale. Weights use q in [-127, 127] (so
 *      -q is representable); activations and outputs use [-128, 127].
 *  Q2  Packing: four int8 per u32, little-endian -- element 4j+b sits in bits [8b, 8b+8) of
 *      word j, two's complement. (`packInt8` / `unpackInt8`.)
 *  Q3  Weight quantization, per output channel c over its inner (reduction) extent:
 *        scale_w[c] = max_k |W[c][k]| / 127   (1 when the row is all zero)
 *        q[c][k]    = clamp(roundHalfAway(W[c][k] / scale_w[c]), -127, 127)
 *      roundHalfAway = round half away from zero (C's round(), Java's Math.round differs!).
 *  Q4  Activation quantization (the network input, and CPU references):
 *        q = clamp(roundHalfAway(x / scale_x), -128, 127)
 *      with scale_x from `calibrateActivationScale` (max |x| / 127 by default).
 *  Q5  Accumulation: acc = sum_k q_x[k] * q_w[c][k], as i32, wrapping on overflow. The sum of
 *      K products is at most 127 * 128 * K in magnitude: keep K < 2^31 / 16256 ~= 132k
 *      (3x3 conv over 14k channels) to stay exact.
 *  Q6  Bias (optional): bias_q[c] = clamp(roundHalfAway(bias[c] / (scale_x * scale_w[c])),
 *      i32); acc += bias_q[c] before requantization.
 *  Q7  Requantization to the output scale, per output channel, with the real multiplier
 *      M[c] = scale_x * scale_w[c] / scale_y represented as an integer pair (mult, shift),
 *      mult in [2^30, 2^31) (or 0 when M is 0), shift in [1, 62]:
 *        y_q = clamp( floor( (acc * mult + 2^(shift-1)) / 2^shift ), -128, 127 )
 *      in exact 64-bit integer arithmetic (one rounding, half up -- toward +infinity; the
 *      WGSL emulates the 64-bit product with 16-bit limbs, see INT64_WGSL). `quantizeMultiplier`
 *      derives (mult, shift): write M = frac * 2^exp with frac in [0.5, 1) (exact, from the
 *      double's exponent bits); mult = roundHalfAway(frac * 2^31); if mult == 2^31 then
 *      mult = 2^30, exp += 1; shift = 31 - exp.
 *  Q8  Activation functions are 256-entry int8 tables built on the CPU: lut[q + 128] =
 *      clamp(roundHalfAway(f(q * scale_in) / scale_out), -128, 127) for q in [-128, 127].
 *      f runs in JS doubles once; Math.exp may differ across engines in the last ulp, so a
 *      table is model data to ship (256 bytes), not something each peer recomputes.
 *  Q9  Convolution: NCHW with channels packed in fours -- an activation tensor is
 *      [batch][C/4][H][W] words (`packActivationsNCHW`), a weight tensor [Cout][Cin/4][KS][KS]
 *      words (`packConvWeights`; Cin padded to a multiple of 4 with zero channels), "same"
 *      zero padding of (KS-1)/2 (a padded tap contributes 0 -- exact, since q = 0 is real 0),
 *      stride 1, groups 1. A linear layer is [rows][K/4] x [N][K/4] -> [rows][N/4].
 */

export const INT8_MIN = -128;
export const INT8_MAX = 127;

/** Round half away from zero (C's round). */
export function roundHalfAway(x: number): number {
  return Math.sign(x) * Math.round(Math.abs(x));
}

function clampInt(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

// ---- Packing (Q2) ----

/** Four int8 per u32, little-endian. `values.length` must be a multiple of 4. */
export function packInt8(values: ArrayLike<number>): Uint32Array<ArrayBuffer> {
  if (values.length % 4 !== 0) throw new Error(`packInt8: ${values.length} values is not a multiple of 4.`);
  const words = new Uint32Array(values.length / 4);
  for (let j = 0; j < words.length; j++) {
    words[j] = ((values[4 * j]! & 0xff) | ((values[4 * j + 1]! & 0xff) << 8) | ((values[4 * j + 2]! & 0xff) << 16) | ((values[4 * j + 3]! & 0xff) << 24)) >>> 0;
  }
  return words;
}

export function unpackInt8(words: ArrayLike<number>, count = 4 * words.length): Int8Array<ArrayBuffer> {
  const values = new Int8Array(count);
  for (let i = 0; i < count; i++) values[i] = (words[i >> 2]! >>> (8 * (i & 3))) & 0xff;
  return values;
}

// ---- Quantization (Q3, Q4) ----

export interface QuantizedWeights {
  /** int8 values in the input's layout. */
  q: Int8Array<ArrayBuffer>;
  /** One scale per output channel. */
  scales: Float64Array<ArrayBuffer>;
}

/** Q3: symmetric per-output-channel int8 quantization of `weights`, laid out as
 * [outChannels][inner] (a linear layer's [N][K], a conv's [Cout][Cin*KS*KS]). */
export function quantizeWeightsPerChannel(weights: ArrayLike<number>, outChannels: number): QuantizedWeights {
  if (weights.length % outChannels !== 0) throw new Error(`quantizeWeightsPerChannel: ${weights.length} weights don't divide into ${outChannels} channels.`);
  const inner = weights.length / outChannels;
  const q = new Int8Array(weights.length);
  const scales = new Float64Array(outChannels);
  for (let c = 0; c < outChannels; c++) {
    let maxAbs = 0;
    for (let k = 0; k < inner; k++) maxAbs = Math.max(maxAbs, Math.abs(weights[c * inner + k]!));
    const scale = maxAbs > 0 ? maxAbs / 127 : 1;
    scales[c] = scale;
    for (let k = 0; k < inner; k++) q[c * inner + k] = clampInt(roundHalfAway(weights[c * inner + k]! / scale), -127, 127);
  }
  return { q, scales };
}

/** Q4's scale from sample activations: the `percentile` (default 1 = the max) of |x|, over
 * 127. A percentile below 1 trades clipping of outliers for resolution. */
export function calibrateActivationScale(samples: ArrayLike<number>, options: { percentile?: number } = {}): number {
  const percentile = options.percentile ?? 1;
  if (samples.length === 0) return 1;
  let value: number;
  if (percentile >= 1) {
    value = 0;
    for (let i = 0; i < samples.length; i++) value = Math.max(value, Math.abs(samples[i]!));
  } else {
    const sorted = Float64Array.from(samples, Math.abs).sort();
    value = sorted[Math.min(sorted.length - 1, Math.floor(percentile * sorted.length))]!;
  }
  return value > 0 ? value / 127 : 1;
}

/** Q4: activations to int8 at `scale`. */
export function quantizeActivations(x: ArrayLike<number>, scale: number): Int8Array<ArrayBuffer> {
  const q = new Int8Array(x.length);
  for (let i = 0; i < x.length; i++) q[i] = clampInt(roundHalfAway(x[i]! / scale), INT8_MIN, INT8_MAX);
  return q;
}

export function dequantize(q: ArrayLike<number>, scale: number): Float32Array<ArrayBuffer> {
  return Float32Array.from({ length: q.length }, (_, i) => q[i]! * scale);
}

// ---- Requantization parameters (Q6, Q7) ----

export interface Requant {
  mult: number;
  shift: number;
}

/** Exact frexp: M = frac * 2^exp with frac in [0.5, 1), read off the double's bits. */
function frexp(m: number): { frac: number; exp: number } {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, m);
  const exp = ((view.getUint32(0) >>> 20) & 0x7ff) - 1022;
  return { frac: m * 2 ** -exp, exp };
}

/** Q7: the integer representation of a real multiplier in (0, 2^30). */
export function quantizeMultiplier(m: number): Requant {
  if (!(m >= 0) || !Number.isFinite(m)) throw new Error(`quantizeMultiplier: multiplier must be finite and non-negative, got ${m}.`);
  if (m === 0) return { mult: 0, shift: 1 };
  let { frac, exp } = frexp(m);
  let mult = roundHalfAway(frac * 2 ** 31);
  if (mult === 2 ** 31) {
    mult = 2 ** 30;
    exp += 1;
  }
  const shift = 31 - exp;
  if (shift < 1 || shift > 62) throw new Error(`quantizeMultiplier: ${m} needs a shift of ${shift}, outside 1..62 -- rescale the layer.`);
  return { mult, shift };
}

/** Q7 on the CPU, in exact integer arithmetic: the int8 output for an i32 accumulator. */
export function requantizeHost(acc: number, mult: number, shift: number): number {
  const v = (BigInt(acc | 0) * BigInt(mult) + (1n << BigInt(shift - 1))) >> BigInt(shift);
  return Number(v < -128n ? -128n : v > 127n ? 127n : v);
}

/** Per-channel (mult, shift) pairs as the `requant: array<vec2u>` binding's words. */
export function requantParams(scaleX: number, scaleW: ArrayLike<number>, scaleY: number): Uint32Array<ArrayBuffer> {
  const words = new Uint32Array(2 * scaleW.length);
  for (let c = 0; c < scaleW.length; c++) {
    const { mult, shift } = quantizeMultiplier((scaleX * scaleW[c]!) / scaleY);
    words[2 * c] = mult;
    words[2 * c + 1] = shift;
  }
  return words;
}

/** Q6: a float bias as i32 in accumulator units. */
export function quantizeBias(bias: ArrayLike<number>, scaleX: number, scaleW: ArrayLike<number>): Int32Array<ArrayBuffer> {
  const q = new Int32Array(bias.length);
  for (let c = 0; c < bias.length; c++) q[c] = clampInt(roundHalfAway(bias[c]! / (scaleX * scaleW[c]!)), -2147483648, 2147483647);
  return q;
}

// ---- Activation tables (Q8) ----

/** Q8: a 256-entry int8 table of `f`, indexed by q + 128, for an int8 input at `scaleIn`
 * and an int8 output at `scaleOut`. Stored as i32 words for the `lut: array<i32>` binding. */
export function activationLut(f: (x: number) => number, scaleIn: number, scaleOut: number): Int32Array<ArrayBuffer> {
  const lut = new Int32Array(256);
  for (let q = INT8_MIN; q <= INT8_MAX; q++) lut[q + 128] = clampInt(roundHalfAway(f(q * scaleIn) / scaleOut), INT8_MIN, INT8_MAX);
  return lut;
}

export const silu = (x: number): number => x / (1 + Math.exp(-x));

export function siluLut(scaleIn: number, scaleOut: number): Int32Array<ArrayBuffer> {
  return activationLut(silu, scaleIn, scaleOut);
}

// ---- Layouts (Q9) ----

/** [batch][C][H][W] int8 -> [batch][ceil(C/4)][H][W] words, zero channels padding C. */
export function packActivationsNCHW(q: ArrayLike<number>, batch: number, channels: number, height: number, width: number): Uint32Array<ArrayBuffer> {
  const c4 = Math.ceil(channels / 4);
  const plane = height * width;
  const words = new Uint32Array(batch * c4 * plane);
  for (let b = 0; b < batch; b++) {
    for (let c = 0; c < channels; c++) {
      const word = (b * c4 + (c >> 2)) * plane;
      const shift = 8 * (c & 3);
      const src = (b * channels + c) * plane;
      for (let p = 0; p < plane; p++) words[word + p] = (words[word + p]! | ((q[src + p]! & 0xff) << shift)) >>> 0;
    }
  }
  return words;
}

/** The inverse of `packActivationsNCHW`, dropping the padding channels. */
export function unpackActivationsNCHW(words: ArrayLike<number>, batch: number, channels: number, height: number, width: number): Int8Array<ArrayBuffer> {
  const c4 = Math.ceil(channels / 4);
  const plane = height * width;
  const q = new Int8Array(batch * channels * plane);
  for (let b = 0; b < batch; b++) {
    for (let c = 0; c < channels; c++) {
      const word = (b * c4 + (c >> 2)) * plane;
      const shift = 8 * (c & 3);
      const dst = (b * channels + c) * plane;
      for (let p = 0; p < plane; p++) q[dst + p] = (words[word + p]! >>> shift) & 0xff;
    }
  }
  return q;
}

/** [Cout][Cin][KS][KS] int8 -> [Cout][ceil(Cin/4)][KS][KS] words, zero channels padding Cin. */
export function packConvWeights(q: ArrayLike<number>, outChannels: number, inChannels: number, kernelSize: number): Uint32Array<ArrayBuffer> {
  const ci4 = Math.ceil(inChannels / 4);
  const taps = kernelSize * kernelSize;
  const words = new Uint32Array(outChannels * ci4 * taps);
  for (let co = 0; co < outChannels; co++) {
    for (let ci = 0; ci < inChannels; ci++) {
      const word = (co * ci4 + (ci >> 2)) * taps;
      const shift = 8 * (ci & 3);
      const src = (co * inChannels + ci) * taps;
      for (let t = 0; t < taps; t++) words[word + t] = (words[word + t]! | ((q[src + t]! & 0xff) << shift)) >>> 0;
    }
  }
  return words;
}

/** [rows][cols] int8 -> [rows][ceil(cols/4)] words, zero padding each row. The layout of a
 * linear layer's activations ([M][K]) and weights ([N][K]). */
export function packRows(q: ArrayLike<number>, rows: number, cols: number): Uint32Array<ArrayBuffer> {
  const c4 = Math.ceil(cols / 4);
  const words = new Uint32Array(rows * c4);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) words[r * c4 + (c >> 2)] = (words[r * c4 + (c >> 2)]! | ((q[r * cols + c]! & 0xff) << (8 * (c & 3)))) >>> 0;
  }
  return words;
}

export function unpackRows(words: ArrayLike<number>, rows: number, cols: number): Int8Array<ArrayBuffer> {
  const c4 = Math.ceil(cols / 4);
  const q = new Int8Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) q[r * cols + c] = (words[r * c4 + (c >> 2)]! >>> (8 * (c & 3))) & 0xff;
  return q;
}

// ---- WGSL ----

/** 64-bit integer helpers on u32 pairs (x = low word, y = high word), and the Q7
 * requantization. `mulU64` splits into 16-bit limbs; `mulI64` is the two's-complement signed
 * product; `shrI64` an arithmetic shift by 1..63. */
export const INT64_WGSL = /* wgsl */ `
fn mulU64(a: u32, b: u32) -> vec2u {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  let lo = (p00 & 0xffffu) | (mid << 16u);
  let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
  return vec2u(lo, hi);
}
fn negI64(v: vec2u) -> vec2u {
  let lo = ~v.x + 1u;
  return vec2u(lo, ~v.y + select(0u, 1u, lo == 0u));
}
fn mulI64(a: i32, b: i32) -> vec2u {
  let ua = select(bitcast<u32>(a), bitcast<u32>(-a), a < 0);
  let ub = select(bitcast<u32>(b), bitcast<u32>(-b), b < 0);
  let p = mulU64(ua, ub);
  return select(p, negI64(p), (a < 0) != (b < 0));
}
fn addI64(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x + b.x;
  return vec2u(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn shrI64(v: vec2u, s: u32) -> vec2u {
  if (s == 0u) { return v; }
  if (s < 32u) { return vec2u((v.x >> s) | (v.y << (32u - s)), bitcast<u32>(bitcast<i32>(v.y) >> s)); }
  return vec2u(bitcast<u32>(bitcast<i32>(v.y) >> (s - 32u)), bitcast<u32>(bitcast<i32>(v.y) >> 31u));
}
// Q7: clamp(floor((acc * mult + 2^(shift-1)) / 2^shift), -128, 127).
fn requantize(acc: i32, mult: u32, shift: u32) -> i32 {
  var half = vec2u(0u, 0u);
  if (shift > 32u) { half.y = 1u << (shift - 33u); } else { half.x = 1u << (shift - 1u); }
  let r = shrI64(addI64(mulI64(acc, bitcast<i32>(mult)), half), shift);
  let hi = bitcast<i32>(r.y);
  let lo = bitcast<i32>(r.x);
  let fits = (hi == 0 && lo >= 0) || (hi == -1 && lo < 0);
  let saturated = select(0x7fffffff, bitcast<i32>(0x80000000u), hi < 0);
  let v = select(saturated, lo, fits);
  return clamp(v, -128, 127);
}
`;

/** Q2 in WGSL: `i8x4(word) -> vec4i` and `packI8x4(vec4i) -> u32`. */
export const INT8_PACK_WGSL = /* wgsl */ `
fn i8x4(w: u32) -> vec4i {
  return vec4i(bitcast<i32>(w << 24u) >> 24u, bitcast<i32>(w << 16u) >> 24u, bitcast<i32>(w << 8u) >> 24u, bitcast<i32>(w) >> 24u);
}
fn packI8x4(v: vec4i) -> u32 {
  return (bitcast<u32>(v.x) & 0xffu) | ((bitcast<u32>(v.y) & 0xffu) << 8u) | ((bitcast<u32>(v.z) & 0xffu) << 16u) | ((bitcast<u32>(v.w) & 0xffu) << 24u);
}
`;

export const quantModule = kernelModule({ label: "quant", wgsl: `${INT64_WGSL}\n${INT8_PACK_WGSL}` });

export interface QuantKernelOptions {
  /** Fuse a 256-entry activation table (Q8) after requantization: adds a `lut: array<i32>`
   * binding. Default false. */
  lut?: boolean;
  /** Threads per workgroup (1D). Default 64. Must not change the result. */
  workgroupSize?: number;
}

export const QLINEAR_PARAMS = uniformStruct([
  ["rows", "u32"],
  ["k4", "u32"],
  /** Real output columns; columns n..4*n4-1 are padding and come out as 0. */
  ["n", "u32"],
  ["n4", "u32"],
  ["hasBias", "u32"],
] as const);

/** The epilogue shared by both kernels: bias, requantize, optional table, pack. `acc` is a
 * vec4i of four consecutive output channels starting at `co4 * 4`; channels at or past
 * `channels` (the real count) are padding, written as 0, and their bias/requant entries are
 * never read (so those arrays may have the real length). */
function epilogue(lut: boolean, channels: string): string {
  return `var q = vec4i(0);
for (var j = 0u; j < 4u; j = j + 1u) {
  let co = co4 * 4u + j;
  if (co < ${channels}) {
    var a = acc[j];
    if (params.hasBias != 0u) { a = a + bias[co]; }
    let rq = requant[co];
    var v = requantize(a, rq.x, rq.y);
    ${lut ? "v = lut[u32(v + 128)];" : ""}
    q[j] = v;
  }
}`;
}

/**
 * `qlinear`: y[rows][N] = requant(x[rows][K] . w[N][K] + bias), all int8 (packed, Q2/Q9).
 * One invocation per (row, group of 4 output columns): `index = row * n4 + co4`. K is padded
 * to a multiple of 4 by `packRows` (zero weights and activations contribute nothing) and N
 * by the output layout (padding columns are written as 0).
 */
export function qlinearSpec(options: QuantKernelOptions = {}) {
  const lut = options.lut ?? false;
  return {
    label: `qlinear${lut ? "+lut" : ""}`,
    workgroupSize: options.workgroupSize ?? 64,
    uses: [quantModule],
    bindings: {
      params: { uniform: QLINEAR_PARAMS },
      x: { storage: "array<u32>" },
      w: { storage: "array<u32>" },
      bias: { storage: "array<i32>" },
      requant: { storage: "array<vec2u>" },
      ...(lut ? { lut: { storage: "array<i32>" } } : {}),
      y: { storage: "array<u32>", access: "read_write" },
    },
    body: `if (index >= params.rows * params.n4) { return; }
let row = index / params.n4;
let co4 = index % params.n4;
let k4 = params.k4;
var acc = vec4i(0);
for (var k = 0u; k < k4; k = k + 1u) {
  let xv = i8x4(x[row * k4 + k]);
  acc.x = acc.x + dot(xv, i8x4(w[(co4 * 4u) * k4 + k]));
  acc.y = acc.y + dot(xv, i8x4(w[(co4 * 4u + 1u) * k4 + k]));
  acc.z = acc.z + dot(xv, i8x4(w[(co4 * 4u + 2u) * k4 + k]));
  acc.w = acc.w + dot(xv, i8x4(w[(co4 * 4u + 3u) * k4 + k]));
}
${epilogue(lut, "params.n")}
y[index] = packI8x4(q);`,
  } as const satisfies KernelSpec;
}

export const QCONV_PARAMS = uniformStruct([
  ["batch", "u32"],
  ["cin4", "u32"],
  ["height", "u32"],
  ["width", "u32"],
  /** Real output channels; channels cout..4*cout4-1 are padding and come out as 0. */
  ["cout", "u32"],
  ["cout4", "u32"],
  ["hasBias", "u32"],
] as const);

export interface QConvOptions extends QuantKernelOptions {
  /** 1 or 3 (any odd size compiles; "same" zero padding of (size-1)/2). */
  kernelSize: number;
}

/**
 * `qconv2d`: NCHW (packed, Q9) int8 convolution, stride 1, groups 1, "same" zero padding.
 * One invocation per (batch, group of 4 output channels, y, x):
 * `index = ((b * cout4 + co4) * height + y) * width + x`.
 */
export function qconv2dSpec(options: QConvOptions) {
  const ks = options.kernelSize;
  if (!Number.isInteger(ks) || ks < 1 || ks % 2 === 0) throw new Error(`qconv2dSpec: kernelSize must be odd, got ${ks}.`);
  const lut = options.lut ?? false;
  const pad = (ks - 1) / 2;
  return {
    label: `qconv2d${ks}x${ks}${lut ? "+lut" : ""}`,
    workgroupSize: options.workgroupSize ?? 64,
    uses: [quantModule],
    bindings: {
      params: { uniform: QCONV_PARAMS },
      x: { storage: "array<u32>" },
      w: { storage: "array<u32>" },
      bias: { storage: "array<i32>" },
      requant: { storage: "array<vec2u>" },
      ...(lut ? { lut: { storage: "array<i32>" } } : {}),
      y: { storage: "array<u32>", access: "read_write" },
    },
    preamble: `const KS = ${ks}u;\nconst PAD = ${pad}i;`,
    body: `let plane = params.height * params.width;
if (index >= params.batch * params.cout4 * plane) { return; }
let px = index % params.width;
let py = (index / params.width) % params.height;
let co4 = (index / plane) % params.cout4;
let b = index / (plane * params.cout4);
let cin4 = params.cin4;
var acc = vec4i(0);
for (var ky = 0u; ky < KS; ky = ky + 1u) {
  let iy = i32(py) + i32(ky) - PAD;
  if (iy < 0 || iy >= i32(params.height)) { continue; }
  for (var kx = 0u; kx < KS; kx = kx + 1u) {
    let ix = i32(px) + i32(kx) - PAD;
    if (ix < 0 || ix >= i32(params.width)) { continue; }
    let tap = ky * KS + kx;
    let xBase = (b * cin4 * params.height + u32(iy)) * params.width + u32(ix);
    for (var ci4 = 0u; ci4 < cin4; ci4 = ci4 + 1u) {
      let xv = i8x4(x[xBase + ci4 * plane]);
      let wBase = ((co4 * 4u) * cin4 + ci4) * (KS * KS) + tap;
      let wStride = cin4 * KS * KS;
      acc.x = acc.x + dot(xv, i8x4(w[wBase]));
      acc.y = acc.y + dot(xv, i8x4(w[wBase + wStride]));
      acc.z = acc.z + dot(xv, i8x4(w[wBase + 2u * wStride]));
      acc.w = acc.w + dot(xv, i8x4(w[wBase + 3u * wStride]));
    }
  }
}
${epilogue(lut, "params.cout")}
y[index] = packI8x4(q);`,
  } as const satisfies KernelSpec;
}

/** `qlut`: an int8 activation table applied elementwise to a packed tensor (Q8), for the
 * cases where fusing it into the producing kernel isn't wanted. */
export const qlutSpec = {
  label: "qlut",
  workgroupSize: 64,
  uses: [quantModule],
  bindings: {
    lut: { storage: "array<i32>" },
    x: { storage: "array<u32>" },
    y: { storage: "array<u32>", access: "read_write" },
  },
  body: `if (index >= arrayLength(&x)) { return; }
let v = i8x4(x[index]);
y[index] = packI8x4(vec4i(lut[u32(v.x + 128)], lut[u32(v.y + 128)], lut[u32(v.z + 128)], lut[u32(v.w + 128)]));`,
} as const satisfies KernelSpec;

// ---- CPU references ----

export interface QLinearHostInputs {
  /** [rows][k] int8. */
  x: ArrayLike<number>;
  /** [n][k] int8. */
  w: ArrayLike<number>;
  rows: number;
  k: number;
  n: number;
  /** [n] i32, or omitted. */
  bias?: ArrayLike<number>;
  /** `requantParams` words: (mult, shift) per output channel. */
  requant: ArrayLike<number>;
  /** A 256-entry table, applied after requantization. */
  lut?: ArrayLike<number>;
}

/** The int8 output [rows][n] of `qlinear`, by the conventions above. */
export function qlinearHost(input: QLinearHostInputs): Int8Array<ArrayBuffer> {
  const { x, w, rows, k, n, bias, requant, lut } = input;
  const y = new Int8Array(rows * n);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < n; c++) {
      let acc = 0;
      for (let i = 0; i < k; i++) acc += x[r * k + i]! * w[c * k + i]!;
      acc |= 0;
      if (bias) acc = (acc + bias[c]!) | 0;
      let v = requantizeHost(acc, requant[2 * c]!, requant[2 * c + 1]!);
      if (lut) v = lut[v + 128]!;
      y[r * n + c] = v;
    }
  }
  return y;
}

export interface QConv2dHostInputs {
  /** [batch][cin][h][w] int8. */
  x: ArrayLike<number>;
  /** [cout][cin][ks][ks] int8. */
  w: ArrayLike<number>;
  batch: number;
  cin: number;
  height: number;
  width: number;
  cout: number;
  kernelSize: number;
  bias?: ArrayLike<number>;
  requant: ArrayLike<number>;
  lut?: ArrayLike<number>;
}

/** The int8 output [batch][cout][h][w] of `qconv2d`, by the conventions above. */
export function qconv2dHost(input: QConv2dHostInputs): Int8Array<ArrayBuffer> {
  const { x, w, batch, cin, height, width, cout, kernelSize: ks, bias, requant, lut } = input;
  const pad = (ks - 1) / 2;
  const y = new Int8Array(batch * cout * height * width);
  for (let b = 0; b < batch; b++) {
    for (let co = 0; co < cout; co++) {
      for (let py = 0; py < height; py++) {
        for (let px = 0; px < width; px++) {
          let acc = 0;
          for (let ci = 0; ci < cin; ci++) {
            for (let ky = 0; ky < ks; ky++) {
              const iy = py + ky - pad;
              if (iy < 0 || iy >= height) continue;
              for (let kx = 0; kx < ks; kx++) {
                const ix = px + kx - pad;
                if (ix < 0 || ix >= width) continue;
                acc += x[((b * cin + ci) * height + iy) * width + ix]! * w[((co * cin + ci) * ks + ky) * ks + kx]!;
              }
            }
          }
          acc |= 0;
          if (bias) acc = (acc + bias[co]!) | 0;
          let v = requantizeHost(acc, requant[2 * co]!, requant[2 * co + 1]!);
          if (lut) v = lut[v + 128]!;
          y[((b * cout + co) * height + py) * width + px] = v;
        }
      }
    }
  }
  return y;
}
