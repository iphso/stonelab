// Procedural noise in WGSL: 3D gradient noise with analytic derivatives (Quilez), fBm of it,
// and divergence-free curl noise (Bridson, Hourihan & Nordenstam 2007) built from three
// offset potentials -- the turbulence that gives flames their licks without a finer grid.

export const NOISE_WGSL = /* wgsl */ `
fn nhash3(p: vec3i) -> vec3f {
  var q = vec3u(bitcast<vec3u>(p));
  q = q * 1664525u + 1013904223u;
  q.x = q.x + q.y * q.z; q.y = q.y + q.z * q.x; q.z = q.z + q.x * q.y;
  q = q ^ (q >> vec3u(16u));
  q.x = q.x + q.y * q.z; q.y = q.y + q.z * q.x; q.z = q.z + q.x * q.y;
  return vec3f(q) * (2.0 / 4294967295.0) - 1.0;
}
/** Gradient noise in xyz [-1,1]-ish, its gradient in the returned .yzw (value in .x). */
fn gnoised(p: vec3f) -> vec4f {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let ga = nhash3(i + vec3i(0, 0, 0)); let gb = nhash3(i + vec3i(1, 0, 0));
  let gc = nhash3(i + vec3i(0, 1, 0)); let gd = nhash3(i + vec3i(1, 1, 0));
  let ge = nhash3(i + vec3i(0, 0, 1)); let gf = nhash3(i + vec3i(1, 0, 1));
  let gg = nhash3(i + vec3i(0, 1, 1)); let gh = nhash3(i + vec3i(1, 1, 1));
  let va = dot(ga, f - vec3f(0.0, 0.0, 0.0)); let vb = dot(gb, f - vec3f(1.0, 0.0, 0.0));
  let vc = dot(gc, f - vec3f(0.0, 1.0, 0.0)); let vd = dot(gd, f - vec3f(1.0, 1.0, 0.0));
  let ve = dot(ge, f - vec3f(0.0, 0.0, 1.0)); let vf = dot(gf, f - vec3f(1.0, 0.0, 1.0));
  let vg = dot(gg, f - vec3f(0.0, 1.0, 1.0)); let vh = dot(gh, f - vec3f(1.0, 1.0, 1.0));
  let v = va + u.x * (vb - va) + u.y * (vc - va) + u.z * (ve - va) + u.x * u.y * (va - vb - vc + vd)
        + u.y * u.z * (va - vc - ve + vg) + u.z * u.x * (va - vb - ve + vf) + u.x * u.y * u.z * (-va + vb + vc - vd + ve - vf - vg + vh);
  let d = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.z * (ge - ga) + u.x * u.y * (ga - gb - gc + gd)
        + u.y * u.z * (ga - gc - ge + gg) + u.z * u.x * (ga - gb - ge + gf) + u.x * u.y * u.z * (-ga + gb + gc - gd + ge - gf - gg + gh)
        + du * (vec3f(vb - va, vc - va, ve - va) + u.yzx * vec3f(va - vb - vc + vd, va - vc - ve + vg, va - vb - ve + vf)
        + u.zxy * vec3f(va - vb - ve + vf, va - vb - vc + vd, va - vc - ve + vg) + u.yzx * u.zxy * (-va + vb + vc - vd + ve - vf - vg + vh));
  return vec4f(v, d);
}
/** fBm of gnoised, value and gradient, \`octaves\` octaves, lacunarity 2, gain 0.5. */
fn fbmd(p: vec3f, octaves: i32) -> vec4f {
  var sum = vec4f(0.0);
  var amp = 0.5;
  var freq = 1.0;
  for (var o = 0; o < octaves; o = o + 1) {
    let n = gnoised(p * freq);
    sum = sum + amp * vec4f(n.x, n.yzw * freq);
    freq = freq * 2.0;
    amp = amp * 0.5;
  }
  return sum;
}
/** Divergence-free noise: curl of a vector potential made of three offset fBm fields. */
fn curlNoise(p: vec3f, octaves: i32) -> vec3f {
  let a = fbmd(p, octaves).yzw;
  let b = fbmd(p + vec3f(31.416, -47.853, 12.679), octaves).yzw;
  let c = fbmd(p + vec3f(-23.17, 9.231, 71.94), octaves).yzw;
  return vec3f(c.y - b.z, a.z - c.x, b.x - a.y);
}
`;
