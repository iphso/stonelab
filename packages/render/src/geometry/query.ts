// Lifted from Loom (src/physics/geom.ts): allocation-free ray/triangle, closest point and capsule queries.
// Allocation-free geometry for the collider queries: plain numbers in, results in small out arrays.

/** Ray (origin o, unit direction d) against a capsule (segment a-b, radius r): the entry distance, or Infinity. */
export function rayCapsule(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number,
  ax: number, ay: number, az: number, bx: number, by: number, bz: number, r: number): number {
  const bax = bx - ax, bay = by - ay, baz = bz - az;
  const oax = ox - ax, oay = oy - ay, oaz = oz - az;
  const baba = bax * bax + bay * bay + baz * baz;
  const bard = bax * dx + bay * dy + baz * dz;
  const baoa = bax * oax + bay * oay + baz * oaz;
  const rdoa = dx * oax + dy * oay + dz * oaz;
  const oaoa = oax * oax + oay * oay + oaz * oaz;
  const a = baba - bard * bard;
  let b = baba * rdoa - baoa * bard;
  let c = baba * oaoa - baoa * baoa - r * r * baba;
  if (a > 1e-12 * baba) {
    const h = b * b - a * c;
    if (h >= 0) {
      const t = (-b - Math.sqrt(h)) / a;
      const y = baoa + t * bard;
      if (y > 0 && y < baba) return t >= 0 ? t : (c <= 0 ? 0 : Infinity);
    }
  }
  // the caps
  let best = Infinity;
  for (let e = 0; e < 2; e++) {
    const cx = e ? bx : ax, cy = e ? by : ay, cz = e ? bz : az;
    const ocx = ox - cx, ocy = oy - cy, ocz = oz - cz;
    b = dx * ocx + dy * ocy + dz * ocz;
    c = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
    const h = b * b - c;
    if (h < 0) continue;
    const t = -b - Math.sqrt(h);
    if (c <= 0) return 0;
    if (t >= 0 && t < best) best = t;
  }
  return best;
}

/** Parameter (0..1) of the point on segment a-b closest to p. */
export function segParam(px: number, py: number, pz: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number): number {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const l2 = abx * abx + aby * aby + abz * abz;
  if (l2 < 1e-18) return 0;
  return Math.min(1, Math.max(0, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / l2));
}

/**
 * Ray against triangle (a, b, c), both faces (Moller-Trumbore): the distance, or Infinity. `bary` gets the
 * barycentric (u, v) of the hit (weights of b and c).
 */
export function rayTriangle(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, tri: ArrayLike<number>, i: number, bary: Float64Array): number {
  const ax = tri[i]!, ay = tri[i + 1]!, az = tri[i + 2]!;
  const e1x = tri[i + 3]! - ax, e1y = tri[i + 4]! - ay, e1z = tri[i + 5]! - az;
  const e2x = tri[i + 6]! - ax, e2y = tri[i + 7]! - ay, e2z = tri[i + 8]! - az;
  const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-20) return Infinity;
  const inv = 1 / det;
  const tx = ox - ax, ty = oy - ay, tz = oz - az;
  const u = (tx * px + ty * py + tz * pz) * inv;
  if (u < 0 || u > 1) return Infinity;
  const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * inv;
  if (v < 0 || u + v > 1) return Infinity;
  const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
  if (t < 0) return Infinity;
  bary[0] = u; bary[1] = v;
  return t;
}

/** The point of triangle (a, b, c) closest to p, into out[0..2]; out[3], out[4] = barycentric weights of b and c. */
export function closestOnTriangle(px: number, py: number, pz: number, tri: ArrayLike<number>, i: number, out: Float64Array): void {
  const ax = tri[i]!, ay = tri[i + 1]!, az = tri[i + 2]!;
  const bx = tri[i + 3]!, by = tri[i + 4]!, bz = tri[i + 5]!;
  const cx = tri[i + 6]!, cy = tri[i + 7]!, cz = tri[i + 8]!;
  const abx = bx - ax, aby = by - ay, abz = bz - az, acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  const set = (v: number, w: number) => {
    out[0] = ax + abx * v + acx * w; out[1] = ay + aby * v + acy * w; out[2] = az + abz * v + acz * w; out[3] = v; out[4] = w;
  };
  if (d1 <= 0 && d2 <= 0) return set(0, 0);
  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return set(1, 0);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return set(d1 / (d1 - d3), 0);
  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return set(0, 1);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return set(0, d2 / (d2 - d6));
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return set(1 - w, w); }
  const den = 1 / (va + vb + vc);
  return set(vb * den, vc * den);
}
