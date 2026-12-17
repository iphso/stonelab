/** Minimal column-major 4x4 matrix helpers (matches WGSL's mat4x4<f32> layout) --
 * just enough for an orbit camera. No external math library: the surface needed
 * here (perspective, lookAt, multiply) is small and stable enough that a
 * dependency would cost more (a version to track, an API to learn) than it saves. */
export type Mat4 = Float32Array; // length 16, column-major

/** WebGPU clips against NDC z in [0, 1] (Direct3D/Metal convention), NOT OpenGL's
 * [-1, 1] -- using the OpenGL coefficients here would incorrectly near-clip
 * geometry that should be visible, since the hardware clip stage checks
 * `0 <= z <= w` regardless of whether a depth buffer is even bound. */
export function perspective(fovYRadians: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1.0 / Math.tan(fovYRadians / 2);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far / (near - far);
  out[11] = -1;
  out[14] = (far * near) / (near - far);
  return out;
}

export function lookAt(eye: readonly [number, number, number], target: readonly [number, number, number], up: readonly [number, number, number]): Mat4 {
  const zx = eye[0] - target[0];
  const zy = eye[1] - target[1];
  const zz = eye[2] - target[2];
  const zLen = Math.hypot(zx, zy, zz) || 1;
  const z: [number, number, number] = [zx / zLen, zy / zLen, zz / zLen];

  const xx = up[1] * z[2] - up[2] * z[1];
  const xy = up[2] * z[0] - up[0] * z[2];
  const xz = up[0] * z[1] - up[1] * z[0];
  const xLen = Math.hypot(xx, xy, xz) || 1;
  const x: [number, number, number] = [xx / xLen, xy / xLen, xz / xLen];

  const y: [number, number, number] = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];

  const out = new Float32Array(16);
  out[0] = x[0]; out[1] = y[0]; out[2] = z[0]; out[3] = 0;
  out[4] = x[1]; out[5] = y[1]; out[6] = z[1]; out[7] = 0;
  out[8] = x[2]; out[9] = y[2]; out[10] = z[2]; out[11] = 0;
  out[12] = -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]);
  out[13] = -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]);
  out[14] = -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]);
  out[15] = 1;
  return out;
}

export function multiply(a: Mat4, b: Mat4): Mat4 {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += a[k * 4 + row]! * b[col * 4 + k]!;
      }
      out[col * 4 + row] = sum;
    }
  }
  return out;
}

/** General 4x4 inverse (cofactor expansion). Returns null for a singular matrix. Used to
 * unproject screen pixels into world-space rays (e.g. a fullscreen raymarch). */
export function invert(m: Mat4): Mat4 | null {
  const a = m;
  const out = new Float32Array(16);
  const b00 = a[0]! * a[5]! - a[1]! * a[4]!;
  const b01 = a[0]! * a[6]! - a[2]! * a[4]!;
  const b02 = a[0]! * a[7]! - a[3]! * a[4]!;
  const b03 = a[1]! * a[6]! - a[2]! * a[5]!;
  const b04 = a[1]! * a[7]! - a[3]! * a[5]!;
  const b05 = a[2]! * a[7]! - a[3]! * a[6]!;
  const b06 = a[8]! * a[13]! - a[9]! * a[12]!;
  const b07 = a[8]! * a[14]! - a[10]! * a[12]!;
  const b08 = a[8]! * a[15]! - a[11]! * a[12]!;
  const b09 = a[9]! * a[14]! - a[10]! * a[13]!;
  const b10 = a[9]! * a[15]! - a[11]! * a[13]!;
  const b11 = a[10]! * a[15]! - a[11]! * a[14]!;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-20) return null;
  const inv = 1 / det;
  out[0] = (a[5]! * b11 - a[6]! * b10 + a[7]! * b09) * inv;
  out[1] = (a[2]! * b10 - a[1]! * b11 - a[3]! * b09) * inv;
  out[2] = (a[13]! * b05 - a[14]! * b04 + a[15]! * b03) * inv;
  out[3] = (a[10]! * b04 - a[9]! * b05 - a[11]! * b03) * inv;
  out[4] = (a[6]! * b08 - a[4]! * b11 - a[7]! * b07) * inv;
  out[5] = (a[0]! * b11 - a[2]! * b08 + a[3]! * b07) * inv;
  out[6] = (a[14]! * b02 - a[12]! * b05 - a[15]! * b01) * inv;
  out[7] = (a[8]! * b05 - a[10]! * b02 + a[11]! * b01) * inv;
  out[8] = (a[4]! * b10 - a[5]! * b08 + a[7]! * b06) * inv;
  out[9] = (a[1]! * b08 - a[0]! * b10 - a[3]! * b06) * inv;
  out[10] = (a[12]! * b04 - a[13]! * b02 + a[15]! * b00) * inv;
  out[11] = (a[9]! * b02 - a[8]! * b04 - a[11]! * b00) * inv;
  out[12] = (a[5]! * b07 - a[4]! * b09 - a[6]! * b06) * inv;
  out[13] = (a[0]! * b09 - a[1]! * b07 + a[2]! * b06) * inv;
  out[14] = (a[13]! * b01 - a[12]! * b03 - a[14]! * b00) * inv;
  out[15] = (a[8]! * b03 - a[9]! * b01 + a[10]! * b00) * inv;
  return out;
}
