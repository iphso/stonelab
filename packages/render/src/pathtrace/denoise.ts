// The fire denoiser: WGSL inference of the kernel-predicting temporal network trained in vtxshade/denoise
// (model.py). A U-Net reads the frame's features and its two neighbours' (warped onto it by camera, depth
// and, optionally, gas velocity) and predicts per-pixel 5x5 kernels over all three frames, at full, half
// and quarter resolution, for the scattered light and the emission separately; the kernels are normalised,
// so the result is a weighted average of the noisy radiance (it cannot invent detail). The scales are
// composited coarse to fine with a learned blend.
//
// Input: per frame, the tracer's features as means (featureImage(): FEATURE_CHANNELS floats a pixel, row
// major), uploaded or resolved on the GPU into a storage buffer. Activations are float16 pairs packed in
// u32 (pack2x16float), pixel-major with channels contiguous, so no shader-f16 feature is needed.

const K = 5;
const FRAMES = 3;
const FEAT = 16;
const IN = FEAT + 2 * (FEAT + 1);
const CH = 19;
const WG = 64;

export interface DenoiseWeights {
  widths: number[];
  gasWarp: number;
  tensors: { name: string; shape: number[] }[];
  data: string;
}

/** One frame for denoise(): its features (CH floats a pixel, W x H) and camera. */
export interface DenoiseFrame {
  features: GPUBuffer;
  /** Column-major view-projection (clip = viewProj * [p, 1]). */
  viewProj: ArrayLike<number>;
  eye: ArrayLike<number>;
  /** Simulated seconds (for the gas warp). */
  simTime: number;
}

const FEATURES_WGSL = /* wgsl */ `
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
// the network's 16 inputs from a frame's 19 feature means (model.py features())
fn netFeatures(x: array<f32, ${CH}>, r: f32) -> array<f32, ${FEAT}> {
  let L = vec3f(x[0], x[1], x[2]);
  let E = vec3f(x[3], x[4], x[5]);
  let S = max(L - E, vec3f(0.0));
  let Ep = max(E, vec3f(0.0));
  var o: array<f32, ${FEAT}>;
  o[0] = log(1.0 + S.x); o[1] = log(1.0 + S.y); o[2] = log(1.0 + S.z);
  o[3] = log(1.0 + Ep.x); o[4] = log(1.0 + Ep.y); o[5] = log(1.0 + Ep.z);
  for (var i = 0; i < 7; i++) { o[6 + i] = x[6 + i]; }
  o[13] = log(clamp(x[13], 0.01, 1e4)) / 9.21;
  o[14] = log(1.0 + x[17] * r);
  o[15] = log(1.0 + x[18] * r);
  return o;
}`;

function inputSource(): string {
  return /* wgsl */ `${FEATURES_WGSL}
struct U {
  dims: vec4u,       // frame W, H; network w, h
  misc: vec4f,       // 1/sqrt(spp), gas warp, has previous, has next
  dt: vec4f,         // previous, next: simulated seconds from this frame
  invVP: mat4x4f,
  eye: vec4f,
  vpPrev: mat4x4f,
  vpNext: mat4x4f,
  origin: vec4i,     // the network's (0, 0) in the frame (a tile's corner, its halo included; 0 untiled)
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> cur: array<f32>;
@group(0) @binding(2) var<storage, read> prev: array<f32>;
@group(0) @binding(3) var<storage, read> next: array<f32>;
@group(0) @binding(4) var<storage, read_write> inp: array<u32>;   // ${IN} channels, packed
@group(0) @binding(5) var<storage, read_write> sig: array<f32>;   // per pixel: frame, signal, rgb (18)
@group(0) @binding(6) var<storage, read_write> mask: array<f32>;  // per pixel: 3 frames + pad

fn load(which: u32, x: i32, y: i32) -> array<f32, ${CH}> {
  let W = i32(u.dims.x);
  let H = i32(u.dims.y);
  let i = u32(clamp(x, 0, W - 1) + W * clamp(y, 0, H - 1)) * ${CH}u;
  var o: array<f32, ${CH}>;
  for (var c = 0u; c < ${CH}u; c++) {
    if (which == 0u) { o[c] = cur[i + c]; } else if (which == 1u) { o[c] = prev[i + c]; } else { o[c] = next[i + c]; }
  }
  return o;
}

// grid_sample(bilinear, padding border, align_corners false) of a neighbour at normalised (gx, gy)
fn sampleAt(which: u32, g: vec2f) -> array<f32, ${CH}> {
  let W = f32(u.dims.x);
  let H = f32(u.dims.y);
  let ix = clamp(((g.x + 1.0) * W - 1.0) * 0.5, 0.0, W - 1.0);
  let iy = clamp(((g.y + 1.0) * H - 1.0) * 0.5, 0.0, H - 1.0);
  let x0 = i32(floor(ix));
  let y0 = i32(floor(iy));
  let fx = ix - f32(x0);
  let fy = iy - f32(y0);
  let a = load(which, x0, y0);
  let b = load(which, x0 + 1, y0);
  let c = load(which, x0, y0 + 1);
  let d = load(which, x0 + 1, y0 + 1);
  var o: array<f32, ${CH}>;
  for (var k = 0u; k < ${CH}u; k++) {
    o[k] = (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy;
  }
  return o;
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = vec3u(gi.x + gi.y * nw.x * ${WG}u, gi.z, 0u);
  let w = u.dims.z;
  let h = u.dims.w;
  if (g.x >= w * h) { return; }
  let px = i32(g.x % w) + u.origin.x;
  let py = i32(g.x / w) + u.origin.y;
  let W = f32(u.dims.x);
  let H = f32(u.dims.y);
  let c = load(0u, px, py);
  var v: array<f32, ${IN}>;
  let fc = netFeatures(c, u.misc.x);
  for (var k = 0; k < ${FEAT}; k++) { v[k] = fc[k]; }
  var sg: array<f32, 18>;
  var mk = vec4f(1.0, 0.0, 0.0, 0.0);
  let L = vec3f(c[0], c[1], c[2]);
  let E = vec3f(c[3], c[4], c[5]);
  let S0 = max(L - E, vec3f(0.0));
  let E0 = max(E, vec3f(0.0));
  sg[0] = S0.x; sg[1] = S0.y; sg[2] = S0.z; sg[3] = E0.x; sg[4] = E0.y; sg[5] = E0.z;
  // the camera ray through this pixel's centre, out to its depth
  let xc = f32(clamp(px, 0, i32(u.dims.x) - 1)) + 0.5;
  let yc = f32(clamp(py, 0, i32(u.dims.y) - 1)) + 0.5;
  let mid = u.invVP * vec4f(xc / W * 2.0 - 1.0, 1.0 - yc / H * 2.0, 0.5, 1.0);
  let rd = normalize(mid.xyz / mid.w - u.eye.xyz);
  let vel = vec3f(c[14], c[15], c[16]) * u.misc.y;
  for (var n = 0u; n < 2u; n++) {
    let has = select(u.misc.z, u.misc.w, n == 1u) > 0.5;
    var nb = c;
    var ok = 0.0;
    if (has) {
      let dt = select(u.dt.x, u.dt.y, n == 1u);
      let p = u.eye.xyz + rd * c[13] + vel * dt;
      var vp = u.vpPrev;
      if (n == 1u) { vp = u.vpNext; }
      let cl = vp * vec4f(p, 1.0);
      let q = cl.xy / max(cl.w, 1e-4);
      let gq = vec2f(q.x, -q.y);
      ok = select(0.0, 1.0, cl.w > 1e-4 && abs(gq.x) <= 1.0 && abs(gq.y) <= 1.0);
      nb = sampleAt(n + 1u, gq);
    }
    let ff = netFeatures(nb, u.misc.x);
    let o = ${FEAT}u + n * ${FEAT + 1}u;
    for (var k = 0u; k < ${FEAT}u; k++) { v[o + k] = ff[k]; }
    v[o + ${FEAT}u] = ok;
    let Ln = vec3f(nb[0], nb[1], nb[2]);
    let En = vec3f(nb[3], nb[4], nb[5]);
    let Sn = max(Ln - En, vec3f(0.0));
    let Enp = max(En, vec3f(0.0));
    let so = 6u * (n + 1u);
    sg[so] = Sn.x; sg[so + 1u] = Sn.y; sg[so + 2u] = Sn.z; sg[so + 3u] = Enp.x; sg[so + 4u] = Enp.y; sg[so + 5u] = Enp.z;
    mk[n + 1u] = ok;
  }
  for (var k = 0u; k < ${IN / 2}u; k++) { inp[g.x * ${IN / 2}u + k] = pack2x16float(vec2f(v[2u * k], v[2u * k + 1u])); }
  for (var k = 0u; k < 18u; k++) { sig[g.x * 18u + k] = sg[k]; }
  for (var k = 0u; k < 4u; k++) { mask[g.x * 4u + k] = mk[k]; }
}`;
}

/** A 3x3 convolution (zero padding) + ReLU over inputs A (optionally nearest-upsampled from half
 * resolution) and B, concatenated in that order; out channels in groups of 8 along dispatch y. */
function convSource(ca: number, cb: number, upA: boolean, cout: number): string {
  const cin = ca + cb;
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> dims: vec4u; // w, h (output)
@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read> Wt: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<u32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = vec3u(gi.x + gi.y * nw.x * ${WG}u, gi.z, 0u);
  let w = i32(dims.x);
  let h = i32(dims.y);
  if (g.x >= dims.x * dims.y) { return; }
  let x = i32(g.x % dims.x);
  let y = i32(g.x / dims.x);
  let o0 = g.y * 8u;
  var acc: array<f32, 8>;
  for (var k = 0u; k < 8u; k++) { acc[k] = Wt[${cout * cin * 9}u + o0 + k]; }
  for (var t = 0; t < 9; t++) {
    let xx = x + t % 3 - 1;
    let yy = y + t / 3 - 1;
    if (xx < 0 || yy < 0 || xx >= w || yy >= h) { continue; }
    ${upA ? `let ia = u32((xx / 2) + (w / 2) * (yy / 2)) * ${ca / 2}u;` : `let ia = u32(xx + w * yy) * ${ca / 2}u;`}
    for (var i = 0u; i < ${ca / 2}u; i++) {
      let v = unpack2x16float(A[ia + i]);
      for (var k = 0u; k < 8u; k++) {
        let wi = ((o0 + k) * ${cin}u + 2u * i) * 9u + u32(t);
        acc[k] += Wt[wi] * v.x + Wt[wi + 9u] * v.y;
      }
    }
    ${cb ? `let ib = u32(xx + w * yy) * ${cb / 2}u;
    for (var i = 0u; i < ${cb / 2}u; i++) {
      let v = unpack2x16float(B[ib + i]);
      for (var k = 0u; k < 8u; k++) {
        let wi = ((o0 + k) * ${cin}u + ${ca}u + 2u * i) * 9u + u32(t);
        acc[k] += Wt[wi] * v.x + Wt[wi + 9u] * v.y;
      }
    }` : ""}
  }
  for (var k = 0u; k < 4u; k++) {
    O[g.x * ${cout / 2}u + o0 / 2u + k] = pack2x16float(max(vec2f(acc[2u * k], acc[2u * k + 1u]), vec2f(0.0)));
  }
}`;
}

/** 2x2 average pool of packed activations (C channels) to half resolution. */
function poolSource(c: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> dims: vec4u; // w, h (output)
@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read_write> O: array<u32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = vec3u(gi.x + gi.y * nw.x * ${WG}u, gi.z, 0u);
  if (g.x >= dims.x * dims.y) { return; }
  let x = g.x % dims.x;
  let y = g.x / dims.x;
  let W = dims.x * 2u;
  for (var i = 0u; i < ${c / 2}u; i++) {
    let s = unpack2x16float(A[(2u * x + W * 2u * y) * ${c / 2}u + i]) + unpack2x16float(A[(2u * x + 1u + W * 2u * y) * ${c / 2}u + i])
      + unpack2x16float(A[(2u * x + W * (2u * y + 1u)) * ${c / 2}u + i]) + unpack2x16float(A[(2u * x + 1u + W * (2u * y + 1u)) * ${c / 2}u + i]);
    O[g.x * ${c / 2}u + i] = pack2x16float(0.25 * s);
  }
}`;
}

/** 2x2 average pool of float32 data (n floats a pixel). */
function poolF32Source(n: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> dims: vec4u;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = vec3u(gi.x + gi.y * nw.x * ${WG}u, gi.z, 0u);
  if (g.x >= dims.x * dims.y) { return; }
  let x = g.x % dims.x;
  let y = g.x / dims.x;
  let W = dims.x * 2u;
  for (var i = 0u; i < ${n}u; i++) {
    O[g.x * ${n}u + i] = 0.25 * (A[(2u * x + W * 2u * y) * ${n}u + i] + A[(2u * x + 1u + W * 2u * y) * ${n}u + i]
      + A[(2u * x + W * (2u * y + 1u)) * ${n}u + i] + A[(2u * x + 1u + W * (2u * y + 1u)) * ${n}u + i]);
  }
}`;
}

/** One scale's kernels: the 1x1 head on the decoder features (C channels), softmax over the three frames'
 * 5x5 taps (invalid frames out), applied to both signals. Writes 8 floats a pixel: scattered rgb, emission
 * rgb, and (blend) the two signals' blend weights with the coarser scale. */
function kernelSource(c: number, blend: boolean): string {
  const taps = FRAMES * K * K;
  const outs = 2 * taps + (blend ? 2 : 0);
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> dims: vec4u;
@group(0) @binding(1) var<storage, read> Y: array<u32>;
@group(0) @binding(2) var<storage, read> Wt: array<f32>; // ${outs} x ${c}, then ${outs} biases
@group(0) @binding(3) var<storage, read> sig: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = vec3u(gi.x + gi.y * nw.x * ${WG}u, gi.z, 0u);
  let w = i32(dims.x);
  let h = i32(dims.y);
  if (g.x >= dims.x * dims.y) { return; }
  let x = i32(g.x % dims.x);
  let y = i32(g.x / dims.x);
  var f: array<f32, ${c}>;
  for (var i = 0u; i < ${c / 2}u; i++) { let v = unpack2x16float(Y[g.x * ${c / 2}u + i]); f[2u * i] = v.x; f[2u * i + 1u] = v.y; }
  var lm: array<f32, ${FRAMES}>;
  for (var fr = 0u; fr < ${FRAMES}u; fr++) { lm[fr] = log(max(mask[g.x * 4u + fr], 1e-6)); }
  for (var s = 0u; s < 2u; s++) {
    var lg: array<f32, ${taps}>;
    var mx = -1e30;
    for (var j = 0u; j < ${taps}u; j++) {
      let o = s * ${taps}u + j;
      var a = Wt[${outs * c}u + o];
      for (var i = 0u; i < ${c}u; i++) { a += Wt[o * ${c}u + i] * f[i]; }
      a += lm[j / ${K * K}u];
      lg[j] = a;
      mx = max(mx, a);
    }
    var sum = 0.0;
    var acc = vec3f(0.0);
    for (var j = 0u; j < ${taps}u; j++) {
      let e = exp(lg[j] - mx);
      sum += e;
      let fr = j / ${K * K}u;
      let t = i32(j % ${K * K}u);
      let xx = clamp(x + t % ${K} - ${K >> 1}, 0, w - 1);
      let yy = clamp(y + t / ${K} - ${K >> 1}, 0, h - 1);
      let b = u32(xx + w * yy) * 18u + fr * 6u + s * 3u;
      acc += e * vec3f(sig[b], sig[b + 1u], sig[b + 2u]);
    }
    acc /= sum;
    O[g.x * 8u + s * 3u] = acc.x;
    O[g.x * 8u + s * 3u + 1u] = acc.y;
    O[g.x * 8u + s * 3u + 2u] = acc.z;
    ${blend ? `var bl = Wt[${outs * c}u + ${2 * taps}u + s];
    for (var i = 0u; i < ${c}u; i++) { bl += Wt[(${2 * taps}u + s) * ${c}u + i] * f[i]; }
    O[g.x * 8u + 6u + s] = 1.0 / (1.0 + exp(-bl));` : ""}
  }
}`;
}

/** Coarse to fine: fine + blend * (up(coarse result) - up(pool(fine))), per signal. `last` writes the sum of
 * the two signals to the output texture (and the two signals, 6 floats a pixel, to `res`). */
function compositeSource(last: boolean): string {
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> dims: vec4u; // w, h of the fine scale
@group(0) @binding(1) var<storage, read> fine: array<f32>;   // 8 a pixel (kernelSource)
@group(0) @binding(2) var<storage, read> coarse: array<f32>; // 8 a pixel: rgb, rgb at half resolution
@group(0) @binding(3) var<storage, read_write> res: array<f32>;
${last ? `@group(0) @binding(4) var out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> tile: array<vec4i, 2>; // origin in the frame, interior x0, y0; interior x1, y1, frame W, H` : ""}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let g = vec3u(gi.x + gi.y * nw.x * ${WG}u, gi.z, 0u);
  if (g.x >= dims.x * dims.y) { return; }
  let x = g.x % dims.x;
  let y = g.x / dims.x;
  let cx = x / 2u;
  let cy = y / 2u;
  let cw = dims.x / 2u;
  let ci = cx + cw * cy;
  var o: array<f32, 8>;
  for (var k = 0u; k < 6u; k++) {
    let low = 0.25 * (fine[(2u * cx + dims.x * 2u * cy) * 8u + k] + fine[(2u * cx + 1u + dims.x * 2u * cy) * 8u + k]
      + fine[(2u * cx + dims.x * (2u * cy + 1u)) * 8u + k] + fine[(2u * cx + 1u + dims.x * (2u * cy + 1u)) * 8u + k]);
    let a = fine[g.x * 8u + 6u + k / 3u];
    o[k] = fine[g.x * 8u + k] + a * (coarse[ci * 8u + k] - low);
    res[g.x * 8u + k] = o[k];
  }
  ${last ? `let xi = i32(x);
  let yi = i32(y);
  let fx = xi + tile[0].x;
  let fy = yi + tile[0].y;
  if (xi >= tile[0].z && yi >= tile[0].w && xi < tile[1].x && yi < tile[1].y && fx < tile[1].z && fy < tile[1].w) {
    textureStore(out, vec2u(u32(fx), u32(fy)), vec4f(o[0] + o[3], o[1] + o[4], o[2] + o[5], 1.0));
  }` : ""}
}`;
}

function inverse4(m: ArrayLike<number>): Float32Array {
  // (column-major in and out; cofactor expansion)
  const a = Array.from(m), inv = new Array<number>(16);
  inv[0] = a[5]! * a[10]! * a[15]! - a[5]! * a[11]! * a[14]! - a[9]! * a[6]! * a[15]! + a[9]! * a[7]! * a[14]! + a[13]! * a[6]! * a[11]! - a[13]! * a[7]! * a[10]!;
  inv[4] = -a[4]! * a[10]! * a[15]! + a[4]! * a[11]! * a[14]! + a[8]! * a[6]! * a[15]! - a[8]! * a[7]! * a[14]! - a[12]! * a[6]! * a[11]! + a[12]! * a[7]! * a[10]!;
  inv[8] = a[4]! * a[9]! * a[15]! - a[4]! * a[11]! * a[13]! - a[8]! * a[5]! * a[15]! + a[8]! * a[7]! * a[13]! + a[12]! * a[5]! * a[11]! - a[12]! * a[7]! * a[9]!;
  inv[12] = -a[4]! * a[9]! * a[14]! + a[4]! * a[10]! * a[13]! + a[8]! * a[5]! * a[14]! - a[8]! * a[6]! * a[13]! - a[12]! * a[5]! * a[10]! + a[12]! * a[6]! * a[9]!;
  inv[1] = -a[1]! * a[10]! * a[15]! + a[1]! * a[11]! * a[14]! + a[9]! * a[2]! * a[15]! - a[9]! * a[3]! * a[14]! - a[13]! * a[2]! * a[11]! + a[13]! * a[3]! * a[10]!;
  inv[5] = a[0]! * a[10]! * a[15]! - a[0]! * a[11]! * a[14]! - a[8]! * a[2]! * a[15]! + a[8]! * a[3]! * a[14]! + a[12]! * a[2]! * a[11]! - a[12]! * a[3]! * a[10]!;
  inv[9] = -a[0]! * a[9]! * a[15]! + a[0]! * a[11]! * a[13]! + a[8]! * a[1]! * a[15]! - a[8]! * a[3]! * a[13]! - a[12]! * a[1]! * a[11]! + a[12]! * a[3]! * a[9]!;
  inv[13] = a[0]! * a[9]! * a[14]! - a[0]! * a[10]! * a[13]! - a[8]! * a[1]! * a[14]! + a[8]! * a[2]! * a[13]! + a[12]! * a[1]! * a[10]! - a[12]! * a[2]! * a[9]!;
  inv[2] = a[1]! * a[6]! * a[15]! - a[1]! * a[7]! * a[14]! - a[5]! * a[2]! * a[15]! + a[5]! * a[3]! * a[14]! + a[13]! * a[2]! * a[7]! - a[13]! * a[3]! * a[6]!;
  inv[6] = -a[0]! * a[6]! * a[15]! + a[0]! * a[7]! * a[14]! + a[4]! * a[2]! * a[15]! - a[4]! * a[3]! * a[14]! - a[12]! * a[2]! * a[7]! + a[12]! * a[3]! * a[6]!;
  inv[10] = a[0]! * a[5]! * a[15]! - a[0]! * a[7]! * a[13]! - a[4]! * a[1]! * a[15]! + a[4]! * a[3]! * a[13]! + a[12]! * a[1]! * a[7]! - a[12]! * a[3]! * a[5]!;
  inv[14] = -a[0]! * a[5]! * a[14]! + a[0]! * a[6]! * a[13]! + a[4]! * a[1]! * a[14]! - a[4]! * a[2]! * a[13]! - a[12]! * a[1]! * a[6]! + a[12]! * a[2]! * a[5]!;
  inv[3] = -a[1]! * a[6]! * a[11]! + a[1]! * a[7]! * a[10]! + a[5]! * a[2]! * a[11]! - a[5]! * a[3]! * a[10]! - a[9]! * a[2]! * a[7]! + a[9]! * a[3]! * a[6]!;
  inv[7] = a[0]! * a[6]! * a[11]! - a[0]! * a[7]! * a[10]! - a[4]! * a[2]! * a[11]! + a[4]! * a[3]! * a[10]! + a[8]! * a[2]! * a[7]! - a[8]! * a[3]! * a[6]!;
  inv[11] = -a[0]! * a[5]! * a[11]! + a[0]! * a[7]! * a[9]! + a[4]! * a[1]! * a[11]! - a[4]! * a[3]! * a[9]! - a[8]! * a[1]! * a[7]! + a[8]! * a[3]! * a[5]!;
  inv[15] = a[0]! * a[5]! * a[10]! - a[0]! * a[6]! * a[9]! - a[4]! * a[1]! * a[10]! + a[4]! * a[2]! * a[9]! + a[8]! * a[1]! * a[6]! - a[8]! * a[2]! * a[5]!;
  const det = a[0]! * inv[0]! + a[1]! * inv[4]! + a[2]! * inv[8]! + a[3]! * inv[12]!;
  return new Float32Array(inv.map((v) => v / det));
}

interface Stage { pipeline: GPUComputePipeline; group: GPUBindGroup; groups: [number, number, number] }

/** A tile's halo (pixels, a multiple of 8): past the U-Net's reach (3x3 convolutions down three halvings and back,
 * and its kernels), so a tiled frame matches the whole one away from the frame's own edges. */
export const TILE_HALO = 96;

/** Workgroups for n pixels (x, y; past the 65535 limit) and z channel groups. */
function grid(n: number, z = 1): [number, number, number] {
  const g = Math.ceil(n / WG);
  return [Math.min(g, 32768), Math.ceil(g / 32768), z];
}

/** The trained denoiser on one GPU device, for frames of W x H (the network runs at the next multiple of 8). With
 * `tile` (pixels, a multiple of 8): the network runs tile by tile, each tile with a halo of TILE_HALO pixels on
 * every side (the U-Net's reach) that is computed and thrown away, so its buffers are a tile's, not the frame's
 * (4K in about a quarter of the memory); the frame's features are read where each tile sits. */
export class FireDenoiser {
  readonly W: number;
  readonly H: number;
  private readonly w: number;
  private readonly h: number;
  private readonly weights: DenoiseWeights;
  private readonly tensors = new Map<string, GPUBuffer>();
  private readonly buffers: GPUBuffer[] = [];
  private readonly inputUniforms: GPUBuffer[];
  private readonly tileUniforms: GPUBuffer[];
  /** Per tile: origin x, y; interior x0, y0, x1, y1 (network pixels); frame W, H. */
  private readonly tiles: number[][];
  private stages: Stage[] = [];
  private inputPipe: GPUComputePipeline;
  private readonly sig: GPUBuffer[];
  private readonly mask: GPUBuffer[];
  private readonly inp: GPUBuffer;
  /** The last run's two signals at full network resolution (8 floats a pixel: scattered rgb, emission rgb). */
  readonly result: GPUBuffer;
  private outStage: { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout; entries: GPUBindGroupEntry[] } | null = null;

  /** `net`: the network's own size (multiples of 8; default W and H rounded up, the frame's edge
   * repeated), for checking against PyTorch on a crop. */
  constructor(private readonly device: GPUDevice, weights: DenoiseWeights, W: number, H: number, net?: [number, number], tile?: number) {
    this.weights = weights;
    this.W = W;
    this.H = H;
    const t = tile ? Math.ceil(tile / 8) * 8 : 0;
    const tiled = t > 0 && (t < W || t < H);
    this.w = tiled ? Math.min(t, Math.ceil(W / 8) * 8) + 2 * TILE_HALO : (net?.[0] ?? Math.ceil(W / 8) * 8);
    this.h = tiled ? Math.min(t, Math.ceil(H / 8) * 8) + 2 * TILE_HALO : (net?.[1] ?? Math.ceil(H / 8) * 8);
    // the tiles: the network's corner in the frame and the interior it writes (all of it, untiled)
    const tw = this.w - 2 * TILE_HALO, th = this.h - 2 * TILE_HALO;
    this.tiles = tiled
      ? Array.from({ length: Math.ceil(H / th) * Math.ceil(W / tw) }, (_, k) => {
          const i = k % Math.ceil(W / tw), j = Math.floor(k / Math.ceil(W / tw));
          return [i * tw - TILE_HALO, j * th - TILE_HALO, TILE_HALO, TILE_HALO, TILE_HALO + tw, TILE_HALO + th, W, H];
        })
      : [[0, 0, 0, 0, W, H, W, H]];
    const raw = Uint8Array.from(atob(weights.data), (c) => c.charCodeAt(0));
    const f = new Float32Array(raw.buffer);
    let off = 0;
    const host = new Map<string, Float32Array>();
    for (const t of weights.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      host.set(t.name, f.subarray(off, off + n));
      off += n;
    }
    // one buffer per layer: weights then biases
    const layer = (name: string) => {
      const wt = host.get(`${name}.weight`)!, b = host.get(`${name}.bias`)!;
      const buf = device.createBuffer({ size: (wt.length + b.length) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: `denoise ${name}` });
      const all = new Float32Array(wt.length + b.length);
      all.set(wt);
      all.set(b, wt.length);
      device.queue.writeBuffer(buf, 0, all);
      this.tensors.set(name, buf);
      return buf;
    };
    const [c0, c1, c2, c3] = weights.widths as [number, number, number, number];
    const px = (l: number) => (this.w >> l) * (this.h >> l);
    const act = (l: number, c: number, label: string) => this.buffer(px(l) * c * 2, label);
    const dimsBuf = (l: number) => {
      const b = this.buffer(16, "denoise dims", GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(b, 0, new Uint32Array([this.w >> l, this.h >> l, this.W, this.H]));
      return b;
    };
    const dims = [0, 1, 2, 3].map(dimsBuf);
    this.inputUniforms = this.tiles.map(() => this.buffer(272, "denoise input", GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    this.tileUniforms = this.tiles.map((tl) => {
      const b = this.buffer(32, "denoise tile", GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(b, 0, new Int32Array(tl));
      return b;
    });
    this.inp = act(0, IN, "denoise input");
    this.sig = [0, 1, 2].map((l) => this.buffer(px(l) * 18 * 4, "denoise signals"));
    this.mask = [0, 1, 2].map((l) => this.buffer(px(l) * 4 * 4, "denoise masks"));
    this.result = this.buffer(px(0) * 8 * 4, "denoise result");
    this.inputPipe = this.pipeline(inputSource(), "denoise input");

    const conv = (l: number, A: GPUBuffer, ca: number, B: GPUBuffer | null, cb: number, upA: boolean, name: string, cout: number) => {
      const O = act(l, cout, `denoise ${name}`);
      const pipeline = this.pipeline(convSource(ca, cb, upA, cout), `denoise ${name}`);
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [dims[l]!, A, B, layer(name), O].flatMap((buffer, binding) => (buffer ? [{ binding, resource: { buffer } }] : [])) });
      this.stages.push({ pipeline, group, groups: grid(px(l), cout / 8) });
      return O;
    };
    const pool = (l: number, A: GPUBuffer, c: number) => {
      const O = act(l, c, "denoise pool");
      const pipeline = this.pipeline(poolSource(c), "denoise pool");
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [dims[l]!, A, O].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      this.stages.push({ pipeline, group, groups: grid(px(l)) });
      return O;
    };
    const poolF = (l: number, A: GPUBuffer, O: GPUBuffer, n: number) => {
      const pipeline = this.pipeline(poolF32Source(n), "denoise pool");
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [dims[l]!, A, O].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      this.stages.push({ pipeline, group, groups: grid(px(l)) });
    };
    const chain = (l: number, A: GPUBuffer, ca: number, B: GPUBuffer | null, cb: number, upA: boolean, name: string, cout: number) =>
      conv(l, conv(l, A, ca, B, cb, upA, `${name}.0`, cout), cout, null, 0, false, `${name}.2`, cout);

    // signal and mask pyramids
    poolF(1, this.sig[0]!, this.sig[1]!, 18);
    poolF(2, this.sig[1]!, this.sig[2]!, 18);
    poolF(1, this.mask[0]!, this.mask[1]!, 4);
    poolF(2, this.mask[1]!, this.mask[2]!, 4);
    // the U-Net
    const x0 = chain(0, this.inp, IN, null, 0, false, "e0", c0);
    const x1 = chain(1, pool(1, x0, c0), c0, null, 0, false, "e1", c1);
    const x2 = chain(2, pool(2, x1, c1), c1, null, 0, false, "e2", c2);
    const xb = chain(3, pool(3, x2, c2), c2, null, 0, false, "b", c3);
    const y2 = chain(2, xb, c3, x2, c2, true, "d2", c2);
    const y1 = chain(1, y2, c2, x1, c1, true, "d1", c1);
    const y0 = chain(0, y1, c1, x0, c0, true, "d0", c0);
    // kernels per scale, then coarse to fine
    const kern = (l: number, Y: GPUBuffer, c: number, name: string, blend: boolean) => {
      const O = this.buffer(px(l) * 8 * 4, `denoise ${name}`);
      const pipeline = this.pipeline(kernelSource(c, blend), `denoise ${name}`);
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [dims[l]!, Y, layer(name), this.sig[l]!, this.mask[l]!, O].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      this.stages.push({ pipeline, group, groups: grid(px(l)) });
      return O;
    };
    const k2 = kern(2, y2, c2, "h2", false);
    const k1 = kern(1, y1, c1, "h1", true);
    const k0 = kern(0, y0, c0, "h0", true);
    const o1 = this.buffer(px(1) * 8 * 4, "denoise composite");
    {
      const pipeline = this.pipeline(compositeSource(false), "denoise composite");
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [dims[1]!, k1, k2, o1].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      this.stages.push({ pipeline, group, groups: grid(px(1)) });
    }
    {
      const pipeline = this.pipeline(compositeSource(true), "denoise output");
      this.outStage = { pipeline, layout: pipeline.getBindGroupLayout(0), entries: [dims[0]!, k0, o1, this.result].map((buffer, binding) => ({ binding, resource: { buffer } })) };
    }
  }

  private buffer(size: number, label: string, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST): GPUBuffer {
    const b = this.device.createBuffer({ size: Math.max(size, 16), usage, label });
    this.buffers.push(b);
    return b;
  }

  private pipeline(code: string, label: string): GPUComputePipeline {
    return this.device.createComputePipeline({ layout: "auto", compute: { module: this.device.createShaderModule({ code, label }), entryPoint: "main" }, label });
  }

  static async checkShaders(device: GPUDevice, widths = [32, 48, 64, 96]): Promise<string[]> {
    const [c0, c1, c2, c3] = widths as [number, number, number, number];
    const codes: [string, string][] = [
      ["input", inputSource()], ["conv", convSource(IN, 0, false, c0)], ["conv up", convSource(c3, c2, true, c2)],
      ["pool", poolSource(c0)], ["pool f32", poolF32Source(18)], ["kernel", kernelSource(c0, true)], ["kernel half", kernelSource(c1, true)], ["kernel coarse", kernelSource(c2, false)],
      ["composite", compositeSource(false)], ["output", compositeSource(true)],
    ];
    const out: string[] = [];
    for (const [name, code] of codes) {
      const info = await device.createShaderModule({ code }).getCompilationInfo();
      out.push(...info.messages.filter((m) => m.type === "error").map((m) => `denoise ${name}:${m.lineNum}:${m.linePos} ${m.message}`));
    }
    return out;
  }

  /** Encodes the denoise of `cur` (with its neighbours, where there are any) into `target` (rgba16float
   * storage texture, W x H): the scattered light and the emission, denoised and summed. `spp`: the
   * frames' samples per pixel. */
  encode(encoder: GPUCommandEncoder, target: GPUTextureView, cur: DenoiseFrame, prev: DenoiseFrame | null, next: DenoiseFrame | null, spp: number): void {
    const u = new Float32Array(68);
    new Uint32Array(u.buffer).set([this.W, this.H, this.w, this.h], 0);
    u.set([1 / Math.sqrt(spp), this.weights.gasWarp, prev ? 1 : 0, next ? 1 : 0], 4);
    u.set([prev ? prev.simTime - cur.simTime : 0, next ? next.simTime - cur.simTime : 0, 0, 0], 8);
    u.set(inverse4(cur.viewProj), 12);
    u.set([...Array.from(cur.eye).slice(0, 3), 1], 28);
    u.set(Array.from((prev ?? cur).viewProj), 32);
    u.set(Array.from((next ?? cur).viewProj), 48);
    const pass = encoder.beginComputePass({ label: "denoise" });
    // tile after tile through the same buffers (dispatches in a pass run in order)
    this.tiles.forEach((tl, k) => {
      new Int32Array(u.buffer).set([tl[0]!, tl[1]!, 0, 0], 64);
      this.device.queue.writeBuffer(this.inputUniforms[k]!, 0, u);
      const inGroup = this.device.createBindGroup({
        layout: this.inputPipe.getBindGroupLayout(0),
        entries: [this.inputUniforms[k]!, cur.features, (prev ?? cur).features, (next ?? cur).features, this.inp, this.sig[0]!, this.mask[0]!].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const outGroup = this.device.createBindGroup({ layout: this.outStage!.layout, entries: [...this.outStage!.entries, { binding: 4, resource: target }, { binding: 5, resource: { buffer: this.tileUniforms[k]! } }] });
      pass.setPipeline(this.inputPipe);
      pass.setBindGroup(0, inGroup);
      pass.dispatchWorkgroups(...grid(this.w * this.h));
      for (const s of this.stages) {
        pass.setPipeline(s.pipeline);
        pass.setBindGroup(0, s.group);
        pass.dispatchWorkgroups(...s.groups);
      }
      pass.setPipeline(this.outStage!.pipeline);
      pass.setBindGroup(0, outGroup);
      pass.dispatchWorkgroups(...grid(this.w * this.h));
    });
    pass.end();
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy();
    for (const b of this.tensors.values()) b.destroy();
  }
}
