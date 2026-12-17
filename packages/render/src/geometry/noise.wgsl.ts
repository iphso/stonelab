// Lifted from Loom (src/rocks/noise.wgsl.ts): the WGSL twin of noise.ts.
// WGSL twin of noise.ts: the same integer hash, gradient noise, fBm and ridged fBm, bit for bit in
// the hash and to f32 precision in the noise, so rock fields evaluated on the GPU (sdf.wgsl.ts)
// match the CPU ones the library meshes and the octree are built from. Seeds and lattice
// coordinates are i32 (the CPU's `| 0`); the multiplies wrap as Math.imul does.
export const NOISE_WGSL = /* wgsl */ `
fn rHash(a: i32, b: i32, c: i32, d: i32) -> u32 {
  var h = bitcast<u32>(a) ^ (bitcast<u32>(b) * 0x27d4eb2du) ^ (bitcast<u32>(c) * 0x165667b1u) ^ (bitcast<u32>(d) * 0x9e3779b1u);
  h ^= h >> 16u; h *= 0x7feb352du;
  h ^= h >> 15u; h *= 0x846ca68bu;
  h ^= h >> 16u;
  return h;
}
fn rHash01(a: i32, b: i32, c: i32, d: i32) -> f32 { return f32(rHash(a, b, c, d)) / 4294967296.0; }
fn rGrad(seed: i32, i: i32, j: i32, k: i32, x: f32, y: f32, z: f32) -> f32 {
  switch (rHash(i, j, k, seed) % 12u) {
    case 0u: { return x + y; } case 1u: { return -x + y; } case 2u: { return x - y; } case 3u: { return -x - y; }
    case 4u: { return x + z; } case 5u: { return -x + z; } case 6u: { return x - z; } case 7u: { return -x - z; }
    case 8u: { return y + z; } case 9u: { return -y + z; } case 10u: { return y - z; } default: { return -y - z; }
  }
}
fn rFade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
fn rNoise3(seed: i32, p: vec3f) -> f32 {
  let f0 = floor(p);
  let i = i32(f0.x); let j = i32(f0.y); let k = i32(f0.z);
  let f = p - f0;
  let u = rFade(f.x); let v = rFade(f.y); let w = rFade(f.z);
  let a = mix(rGrad(seed, i, j, k, f.x, f.y, f.z), rGrad(seed, i + 1, j, k, f.x - 1.0, f.y, f.z), u);
  let b = mix(rGrad(seed, i, j + 1, k, f.x, f.y - 1.0, f.z), rGrad(seed, i + 1, j + 1, k, f.x - 1.0, f.y - 1.0, f.z), u);
  let c = mix(rGrad(seed, i, j, k + 1, f.x, f.y, f.z - 1.0), rGrad(seed, i + 1, j, k + 1, f.x - 1.0, f.y, f.z - 1.0), u);
  let d = mix(rGrad(seed, i, j + 1, k + 1, f.x, f.y - 1.0, f.z - 1.0), rGrad(seed, i + 1, j + 1, k + 1, f.x - 1.0, f.y - 1.0, f.z - 1.0), u);
  return mix(mix(a, b, v), mix(c, d, v), w);
}
fn rFbm3(seed: i32, p0: vec3f, oct: i32) -> f32 {
  var p = p0; var s = 0.0; var a = 0.5; var n = 0.0;
  for (var o = 0; o < oct; o++) {
    s += a * rNoise3(seed + o * 101, p);
    n += a;
    p = vec3f(1.6 * p.x + 1.2 * p.z + 0.37, 2.0 * p.y + 0.71, -1.2 * p.x + 1.6 * p.z + 0.13);
    a *= 0.5;
  }
  return s / n;
}
fn rRidged3(seed: i32, p0: vec3f, oct: i32) -> f32 {
  var p = p0; var s = 0.0; var a = 0.5; var n = 0.0;
  for (var o = 0; o < oct; o++) {
    let r = 1.0 - abs(rNoise3(seed + o * 131, p));
    s += a * r * r;
    n += a;
    p = vec3f(1.6 * p.x + 1.2 * p.z + 0.19, 2.0 * p.y + 0.53, -1.2 * p.x + 1.6 * p.z + 0.89);
    a *= 0.5;
  }
  return s / n;
}
`;
