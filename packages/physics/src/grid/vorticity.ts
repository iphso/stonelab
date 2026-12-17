// Vorticity confinement (Fedkiw, Stam & Jensen 2001, "Visual Simulation of Smoke"): numerical
// dissipation smears out small vortices; confinement puts their spin back as a force
//   f = eps * dx * (N x w),   N = grad|w| / |grad|w||,   w = curl u
// WGSL here only: the curl at cell centres from a MAC velocity, and the force from a curl
// field. The caller owns the buffers and folds the force into its own face update.

/** Body of a cell kernel: `curlAt(c)` from a face buffer sampled through faceSamplerWgsl's
 * `faceAt` (no prefix). Result in 1/s for a velocity in m/s and `invDx` = 1/dx. */
export const CURL_WGSL = /* wgsl */ `
fn centreVelocity(c: vec3i) -> vec3f {
  let k = clamp(c, vec3i(0), DIMS - 1);
  return 0.5 * vec3f(
    faceAt(0u, k) + faceAt(0u, k + vec3i(1, 0, 0)),
    faceAt(1u, k) + faceAt(1u, k + vec3i(0, 1, 0)),
    faceAt(2u, k) + faceAt(2u, k + vec3i(0, 0, 1)));
}
fn curlAt(c: vec3i, invDx: f32) -> vec3f {
  let dx = 0.5 * invDx;
  let xp = centreVelocity(c + vec3i(1, 0, 0)); let xm = centreVelocity(c - vec3i(1, 0, 0));
  let yp = centreVelocity(c + vec3i(0, 1, 0)); let ym = centreVelocity(c - vec3i(0, 1, 0));
  let zp = centreVelocity(c + vec3i(0, 0, 1)); let zm = centreVelocity(c - vec3i(0, 0, 1));
  return dx * vec3f((yp.z - ym.z) - (zp.y - zm.y), (zp.x - zm.x) - (xp.z - xm.z), (xp.y - xm.y) - (yp.x - ym.x));
}
`;

/** `confinementAt(c, eps, dx)` over a curl buffer named `curl` (array<vec4f>, w in xyz, |w|
 * in w), as returned per cell by curlAt. Needs gridWgsl. Force in m/s^2. */
export const CONFINEMENT_WGSL = /* wgsl */ `
fn curlMag(c: vec3i) -> f32 { return curl[cellIndex(clamp(c, vec3i(0), DIMS - 1))].w; }
fn confinementAt(c: vec3i, eps: f32, dx: f32) -> vec3f {
  let g = vec3f(
    curlMag(c + vec3i(1, 0, 0)) - curlMag(c - vec3i(1, 0, 0)),
    curlMag(c + vec3i(0, 1, 0)) - curlMag(c - vec3i(0, 1, 0)),
    curlMag(c + vec3i(0, 0, 1)) - curlMag(c - vec3i(0, 0, 1)));
  let len = length(g);
  if (len < 1e-6) { return vec3f(0.0); }
  return eps * dx * cross(g / len, curl[cellIndex(c)].xyz);
}
`;
