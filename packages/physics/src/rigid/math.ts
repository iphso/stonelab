// Small allocation-free maths for the rigid-body reference: quaternions (x, y, z, w) and 3x3
// matrices (row-major) in Float64Arrays at an offset, and the 6x6 symmetric solve AVBD does once
// per body per iteration. Doubles throughout: this is the reference the WGSL (f32, island-relative)
// and WASM ports are measured against.

/** v = q * v * q^-1 for unit q at qs[qo..qo+3]; writes out[oo..oo+2]. */
export function rotate(qs: ArrayLike<number>, qo: number, vx: number, vy: number, vz: number, out: Float64Array, oo = 0): void {
  const x = qs[qo]!, y = qs[qo + 1]!, z = qs[qo + 2]!, w = qs[qo + 3]!;
  // t = 2 (q.xyz x v); v' = v + w t + q.xyz x t
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[oo] = vx + w * tx + (y * tz - z * ty);
  out[oo + 1] = vy + w * ty + (z * tx - x * tz);
  out[oo + 2] = vz + w * tz + (x * ty - y * tx);
}

/** v = q^-1 * v * q (into the body's frame). */
export function rotateInv(qs: ArrayLike<number>, qo: number, vx: number, vy: number, vz: number, out: Float64Array, oo = 0): void {
  const x = -qs[qo]!, y = -qs[qo + 1]!, z = -qs[qo + 2]!, w = qs[qo + 3]!;
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[oo] = vx + w * tx + (y * tz - z * ty);
  out[oo + 1] = vy + w * ty + (z * tx - x * tz);
  out[oo + 2] = vz + w * tz + (x * ty - y * tx);
}

/** q <- normalize(q + 0.5 (r, 0) q): rotate q by the small world-frame rotation vector r. */
export function rotateBy(q: Float64Array, qo: number, rx: number, ry: number, rz: number): void {
  const x = q[qo]!, y = q[qo + 1]!, z = q[qo + 2]!, w = q[qo + 3]!;
  const nx = x + 0.5 * (rw0(rx, ry, rz, x, y, z, w, 0)), ny = y + 0.5 * rw0(rx, ry, rz, x, y, z, w, 1);
  const nz = z + 0.5 * rw0(rx, ry, rz, x, y, z, w, 2), nw = w + 0.5 * (-(rx * x + ry * y + rz * z));
  const l = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
  q[qo] = nx * l; q[qo + 1] = ny * l; q[qo + 2] = nz * l; q[qo + 3] = nw * l;
}
// vector part of (r, 0) * (x, y, z, w): w r + r x q.xyz
function rw0(rx: number, ry: number, rz: number, x: number, y: number, z: number, w: number, c: number): number {
  return c === 0 ? w * rx + (ry * z - rz * y) : c === 1 ? w * ry + (rz * x - rx * z) : w * rz + (rx * y - ry * x);
}

/** The rotation vector taking b to a (a * b^-1, shortest way), into out[0..2]. Exact log map. */
export function rotationBetween(a: ArrayLike<number>, ao: number, b: ArrayLike<number>, bo: number, out: Float64Array): void {
  const ax = a[ao]!, ay = a[ao + 1]!, az = a[ao + 2]!, aw = a[ao + 3]!;
  const bx = -b[bo]!, by = -b[bo + 1]!, bz = -b[bo + 2]!, bw = b[bo + 3]!;
  let x = aw * bx + ax * bw + ay * bz - az * by;
  let y = aw * by - ax * bz + ay * bw + az * bx;
  let z = aw * bz + ax * by - ay * bx + az * bw;
  let w = aw * bw - ax * bx - ay * by - az * bz;
  if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
  const s = Math.sqrt(x * x + y * y + z * z);
  const k = s < 1e-12 ? 2 : (2 * Math.atan2(s, w)) / s;
  out[0] = x * k; out[1] = y * k; out[2] = z * k;
}

/** World inertia R diag(I) R^T for unit q, into m (row-major 3x3) at mo. */
export function worldInertia(q: ArrayLike<number>, qo: number, ix: number, iy: number, iz: number, m: Float64Array, mo = 0): void {
  const x = q[qo]!, y = q[qo + 1]!, z = q[qo + 2]!, w = q[qo + 3]!;
  const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - z * w), r02 = 2 * (x * z + y * w);
  const r10 = 2 * (x * y + z * w), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - x * w);
  const r20 = 2 * (x * z - y * w), r21 = 2 * (y * z + x * w), r22 = 1 - 2 * (x * x + y * y);
  m[mo] = r00 * r00 * ix + r01 * r01 * iy + r02 * r02 * iz;
  m[mo + 1] = r00 * r10 * ix + r01 * r11 * iy + r02 * r12 * iz;
  m[mo + 2] = r00 * r20 * ix + r01 * r21 * iy + r02 * r22 * iz;
  m[mo + 4] = r10 * r10 * ix + r11 * r11 * iy + r12 * r12 * iz;
  m[mo + 5] = r10 * r20 * ix + r11 * r21 * iy + r12 * r22 * iz;
  m[mo + 8] = r20 * r20 * ix + r21 * r21 * iy + r22 * r22 * iz;
  m[mo + 3] = m[mo + 1]!; m[mo + 6] = m[mo + 2]!; m[mo + 7] = m[mo + 5]!;
}

/**
 * Solve A x = b for symmetric positive definite 6x6 A (row-major, 36) by LDL^T, in place: A is
 * destroyed, x overwrites b. Fixed operation order (the GPU and WASM ports follow it).
 */
export function solve6(A: Float64Array, b: Float64Array): void {
  for (let j = 0; j < 6; j++) {
    let d = A[j * 6 + j]!;
    for (let k = 0; k < j; k++) d -= A[j * 6 + k]! * A[j * 6 + k]! * A[k * 6 + k]!;
    A[j * 6 + j] = d;
    for (let i = j + 1; i < 6; i++) {
      let s = A[i * 6 + j]!;
      for (let k = 0; k < j; k++) s -= A[i * 6 + k]! * A[j * 6 + k]! * A[k * 6 + k]!;
      A[i * 6 + j] = s / d;
    }
  }
  for (let i = 0; i < 6; i++) { let s = b[i]!; for (let k = 0; k < i; k++) s -= A[i * 6 + k]! * b[k]!; b[i] = s; }
  for (let i = 0; i < 6; i++) b[i] = b[i]! / A[i * 6 + i]!;
  for (let i = 5; i >= 0; i--) { let s = b[i]!; for (let k = i + 1; k < 6; k++) s -= A[k * 6 + i]! * b[k]!; b[i] = s; }
}
