// Lifted from Loom (src/rocks/contour.ts): dual contouring, for SDF-built parts with sharp edges.
// Dual contouring of a distance field over a narrow band. Fracture faces meet at sharp edges, which
// surface nets would round off at the voxel scale; dual contouring places each cell's vertex at the
// least-squares meeting point of the tangent planes where the surface crosses the cell's edges
// (Ju et al. 2002), regularised toward their mass point so flat and curved regions stay well placed.

type Field = (x: number, y: number, z: number) => number;
export interface Contour { pos: Float32Array; nrm: Float32Array; index: Uint32Array; evals: number }

const BLOCK = 4;

export function gradient(f: Field, x: number, y: number, z: number, e: number, out: number[]): number[] {
  const gx = f(x + e, y, z) - f(x - e, y, z), gy = f(x, y + e, z) - f(x, y - e, z), gz = f(x, y, z + e) - f(x, y, z - e);
  const l = Math.hypot(gx, gy, gz) || 1;
  out[0] = gx / l; out[1] = gy / l; out[2] = gz / l;
  return out;
}

export function contour(f: Field, min: number[], max: number[], h: number): Contour {
  const nx = Math.ceil((max[0]! - min[0]!) / h) + 1, ny = Math.ceil((max[1]! - min[1]!) / h) + 1, nz = Math.ceil((max[2]! - min[2]!) / h) + 1;
  const val = new Float32Array(nx * ny * nz).fill(NaN);
  const P = (i: number, j: number, k: number) => (k * ny + j) * nx + i;
  let evals = 0;
  const X = (i: number) => min[0]! + i * h, Y = (j: number) => min[1]! + j * h, Z = (k: number) => min[2]! + k * h;
  // 1. narrow band: evaluate whole blocks whose centre is within reach of the surface
  const reach = Math.sqrt(3) * BLOCK * h * 0.5 * 1.15 + h;
  for (let bk = 0; bk < nz - 1; bk += BLOCK) for (let bj = 0; bj < ny - 1; bj += BLOCK) for (let bi = 0; bi < nx - 1; bi += BLOCK) {
    const c = f(X(bi + BLOCK / 2), Y(bj + BLOCK / 2), Z(bk + BLOCK / 2)); evals++;
    if (Math.abs(c) > reach) continue;
    for (let k = bk; k <= Math.min(bk + BLOCK, nz - 1); k++) for (let j = bj; j <= Math.min(bj + BLOCK, ny - 1); j++) for (let i = bi; i <= Math.min(bi + BLOCK, nx - 1); i++) {
      const p = P(i, j, k);
      if (Number.isNaN(val[p]!)) { val[p] = f(X(i), Y(j), Z(k)); evals++; }
    }
  }
  // 2. edge crossings: point and normal, shared by the four cells round the edge
  const edgeP: number[] = [], edgeN: number[] = [];
  const edgeId = new Map<number, number>();
  const g = [0, 0, 0];
  const cross = (i: number, j: number, k: number, axis: number): number => {
    const key = P(i, j, k) * 3 + axis;
    const got = edgeId.get(key);
    if (got !== undefined) return got;
    const a = val[P(i, j, k)]!, b = val[axis === 0 ? P(i + 1, j, k) : axis === 1 ? P(i, j + 1, k) : P(i, j, k + 1)]!;
    // secant refinement from the linear guess
    let t0 = 0, t1 = 1, f0 = a, f1 = b, t = a / (a - b);
    const x0 = X(i), y0 = Y(j), z0 = Z(k);
    const at = (s: number) => f(x0 + (axis === 0 ? s * h : 0), y0 + (axis === 1 ? s * h : 0), z0 + (axis === 2 ? s * h : 0));
    for (let it = 0; it < 3; it++) {
      const ft = at(t); evals++;
      if (Math.abs(ft) < h * 1e-4) break;
      if ((ft < 0) === (f0 < 0)) { t0 = t; f0 = ft; } else { t1 = t; f1 = ft; }
      t = t0 + (t1 - t0) * f0 / (f0 - f1);
    }
    const px = x0 + (axis === 0 ? t * h : 0), py = y0 + (axis === 1 ? t * h : 0), pz = z0 + (axis === 2 ? t * h : 0);
    gradient(f, px, py, pz, h * 0.05, g); evals += 6;
    const id = edgeP.length / 3;
    edgeP.push(px, py, pz); edgeN.push(g[0]!, g[1]!, g[2]!);
    edgeId.set(key, id);
    return id;
  };
  // 3. one vertex per cell with a sign change
  const cellV = new Map<number, number>();
  const vpos: number[] = [];
  const E: Array<[number, number, number, number]> = [
    [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 1, 1, 0],
    [0, 0, 0, 1], [1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1],
    [0, 0, 0, 2], [1, 0, 0, 2], [0, 1, 0, 2], [1, 1, 0, 2],
  ];
  const ends = (i: number, j: number, k: number, ax: number) => [val[P(i, j, k)]!, val[ax === 0 ? P(i + 1, j, k) : ax === 1 ? P(i, j + 1, k) : P(i, j, k + 1)]!];
  const cellVertex = (i: number, j: number, k: number): number => {
    const key = P(i, j, k);
    const got = cellV.get(key);
    if (got !== undefined) return got;
    // QEF: sum (n.(x - p))^2 + lambda |x - m|^2
    let a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0, mx = 0, my = 0, mz = 0, n = 0;
    for (const [di, dj, dk, ax] of E) {
      const [va, vb] = ends(i + di, j + dj, k + dk, ax);
      if (Number.isNaN(va!) || Number.isNaN(vb!) || (va! < 0) === (vb! < 0)) continue;
      const e = cross(i + di, j + dj, k + dk, ax);
      const px = edgeP[e * 3]!, py = edgeP[e * 3 + 1]!, pz = edgeP[e * 3 + 2]!;
      const qx = edgeN[e * 3]!, qy = edgeN[e * 3 + 1]!, qz = edgeN[e * 3 + 2]!;
      const d = qx * px + qy * py + qz * pz;
      a00 += qx * qx; a01 += qx * qy; a02 += qx * qz; a11 += qy * qy; a12 += qy * qz; a22 += qz * qz;
      b0 += qx * d; b1 += qy * d; b2 += qz * d;
      mx += px; my += py; mz += pz; n++;
    }
    mx /= n; my /= n; mz /= n;
    const lam = 0.3 * n;
    a00 += lam; a11 += lam; a22 += lam; b0 += lam * mx; b1 += lam * my; b2 += lam * mz;
    // Cramer
    const c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
    const det = a00 * c00 + a01 * c01 + a02 * c02;
    let x = mx, y = my, z = mz;
    if (Math.abs(det) > 1e-12) {
      const c11 = a00 * a22 - a02 * a02, c12 = a01 * a02 - a00 * a12, c22 = a00 * a11 - a01 * a01;
      x = (c00 * b0 + c01 * b1 + c02 * b2) / det;
      y = (c01 * b0 + c11 * b1 + c12 * b2) / det;
      z = (c02 * b0 + c12 * b1 + c22 * b2) / det;
    }
    // keep it in (a little beyond) its cell, or fall back to the mass point
    const lo = -0.25 * h, hi = 1.25 * h;
    if (x - X(i) < lo || x - X(i) > hi || y - Y(j) < lo || y - Y(j) > hi || z - Z(k) < lo || z - Z(k) > hi) { x = mx; y = my; z = mz; }
    const id = vpos.length / 3;
    vpos.push(x, y, z);
    cellV.set(key, id);
    return id;
  };
  // 4. a quad per crossing edge, joining the four cells that share it, wound to face outward
  const tri: number[] = [];
  const quad = (q0: number, q1: number, q2: number, q3: number, e: number) => {
    const nx_ = edgeN[e * 3]!, ny_ = edgeN[e * 3 + 1]!, nz_ = edgeN[e * 3 + 2]!;
    const v = (id: number, c: number) => vpos[id * 3 + c]!;
    // split along the shorter diagonal
    const d02 = (v(q0, 0) - v(q2, 0)) ** 2 + (v(q0, 1) - v(q2, 1)) ** 2 + (v(q0, 2) - v(q2, 2)) ** 2;
    const d13 = (v(q1, 0) - v(q3, 0)) ** 2 + (v(q1, 1) - v(q3, 1)) ** 2 + (v(q1, 2) - v(q3, 2)) ** 2;
    const tris = d02 <= d13 ? [[q0, q1, q2], [q0, q2, q3]] : [[q0, q1, q3], [q1, q2, q3]];
    for (const [a, b, c] of tris) {
      const ux = v(b!, 0) - v(a!, 0), uy = v(b!, 1) - v(a!, 1), uz = v(b!, 2) - v(a!, 2);
      const wx = v(c!, 0) - v(a!, 0), wy = v(c!, 1) - v(a!, 1), wz = v(c!, 2) - v(a!, 2);
      const cx = uy * wz - uz * wy, cy = uz * wx - ux * wz, cz = ux * wy - uy * wx;
      if (cx * nx_ + cy * ny_ + cz * nz_ >= 0) tri.push(a!, b!, c!); else tri.push(a!, c!, b!);
    }
  };
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const a = val[P(i, j, k)]!;
    if (Number.isNaN(a)) continue;
    for (let ax = 0; ax < 3; ax++) {
      if ((ax === 0 && i >= nx - 1) || (ax === 1 && j >= ny - 1) || (ax === 2 && k >= nz - 1)) continue;
      const b = val[ax === 0 ? P(i + 1, j, k) : ax === 1 ? P(i, j + 1, k) : P(i, j, k + 1)]!;
      if (Number.isNaN(b) || (a < 0) === (b < 0)) continue;
      // the four cells around the edge
      const cells = ax === 0 ? [[i, j, k], [i, j - 1, k], [i, j - 1, k - 1], [i, j, k - 1]]
        : ax === 1 ? [[i, j, k], [i, j, k - 1], [i - 1, j, k - 1], [i - 1, j, k]]
        : [[i, j, k], [i - 1, j, k], [i - 1, j - 1, k], [i, j - 1, k]];
      const ids = cells.map(([ci, cj, ck]) => cellVertex(ci!, cj!, ck!));
      if (ids[0] === ids[2] || ids[1] === ids[3]) continue;
      quad(ids[0]!, ids[1]!, ids[2]!, ids[3]!, cross(i, j, k, ax));
    }
  }
  // 5. smooth normals from the field at each vertex
  const pos = new Float32Array(vpos), nrm = new Float32Array(vpos.length);
  for (let v = 0; v < pos.length; v += 3) {
    gradient(f, pos[v]!, pos[v + 1]!, pos[v + 2]!, h * 0.35, g); evals += 6;
    nrm[v] = g[0]!; nrm[v + 1] = g[1]!; nrm[v + 2] = g[2]!;
  }
  return { pos, nrm, index: new Uint32Array(tri), evals };
}
