// Small-strain elasticity on a voxel mask: trilinear hexahedra, 2x2x2 Gauss points, a full anisotropic
// stiffness and an eigenstrain per voxel. Empty voxels are absent, so surfaces are traction free by
// construction (stonelab.elastic's finite differences are not). f64 CPU reference, matrix free:
// element stiffness matrices are kept per material (palette) and scaled per voxel.
//
// Voigt order xx yy zz yz xz xy, engineering shears. Node (i,j,k) is i + (nx+1)(j + (ny+1)k).

export type C6 = Float64Array; // 36, row major

export function isotropic(E: number, nu: number): C6 {
  const C = new Float64Array(36), l = (E * nu) / ((1 + nu) * (1 - 2 * nu)), m = E / (2 * (1 + nu));
  for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) C[6 * i + j] = l; C[7 * i] = l + 2 * m; C[7 * (i + 3)] = m; }
  return C;
}

export interface Orthotropic { E1: number; E2: number; E3: number; nu12: number; nu13: number; nu23: number; G12: number; G13: number; G23: number }

/** Stiffness in the material axes 1, 2, 3 = x, y, z. Throws if not positive definite. */
export function orthotropic(p: Orthotropic): C6 {
  const S = new Float64Array(36);
  S[0] = 1 / p.E1; S[7] = 1 / p.E2; S[14] = 1 / p.E3;
  S[1] = S[6] = -p.nu12 / p.E1; S[2] = S[12] = -p.nu13 / p.E1; S[8] = S[13] = -p.nu23 / p.E2;
  S[21] = 1 / p.G23; S[28] = 1 / p.G13; S[35] = 1 / p.G12;
  return invert6(S);
}

export function invert6(S: C6): C6 {
  // Cholesky: also the positive-definiteness check.
  const L = new Float64Array(36), out = new Float64Array(36);
  for (let i = 0; i < 6; i++) for (let j = 0; j <= i; j++) {
    let v = S[6 * i + j]!;
    for (let k = 0; k < j; k++) v -= L[6 * i + k]! * L[6 * j + k]!;
    if (i === j) { if (!(v > 0)) throw new Error("elastic matrix is not positive definite"); L[7 * i] = Math.sqrt(v); }
    else L[6 * i + j] = v / L[7 * j]!;
  }
  for (let c = 0; c < 6; c++) {
    const y = new Float64Array(6);
    for (let i = 0; i < 6; i++) { let v = i === c ? 1 : 0; for (let k = 0; k < i; k++) v -= L[6 * i + k]! * y[k]!; y[i] = v / L[7 * i]!; }
    for (let i = 5; i >= 0; i--) { let v = y[i]!; for (let k = i + 1; k < 6; k++) v -= L[6 * k + i]! * out[6 * k + c]!; out[6 * i + c] = v / L[7 * i]!; }
  }
  return out;
}

/** Rotate a stiffness; the rows of R are the material axes in global coordinates. */
export function rotate(C: C6, R: readonly (readonly number[])[]): C6 {
  // T maps global engineering strain to material engineering strain; C' = T^t C T.
  const P = [[0, 0], [1, 1], [2, 2], [1, 2], [0, 2], [0, 1]] as const;
  const T = new Float64Array(36);
  for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++) {
    const [i, j] = P[a]!, [k, l] = P[b]!;
    // eps'_ij = R_ik R_jl eps_kl; an off-diagonal eps_kl is half an engineering shear and appears twice.
    const s = k === l ? R[i]![k]! * R[j]![k]! : 0.5 * (R[i]![k]! * R[j]![l]! + R[i]![l]! * R[j]![k]!);
    T[6 * a + b] = a > 2 ? 2 * s : s;
  }
  const out = new Float64Array(36);
  for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++) {
    let v = 0;
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) v += T[6 * i + a]! * C[6 * i + j]! * T[6 * j + b]!;
    out[6 * a + b] = v;
  }
  return out;
}

/** Material axis 1 along `t`, 3 as near z as possible. */
export function frameAlong(t: readonly number[]): number[][] {
  const n = Math.hypot(t[0]!, t[1]!, t[2]!), e1 = t.map((v) => v / n);
  const up = Math.abs(e1[2]!) > 0.99 ? [1, 0, 0] : [0, 0, 1];
  const d = up[0]! * e1[0]! + up[1]! * e1[1]! + up[2]! * e1[2]!;
  let e3 = up.map((v, i) => v - d * e1[i]!); const m = Math.hypot(...e3); e3 = e3.map((v) => v / m);
  const e2 = [e3[1]! * e1[2]! - e3[2]! * e1[1]!, e3[2]! * e1[0]! - e3[0]! * e1[2]!, e3[0]! * e1[1]! - e3[1]! * e1[0]!];
  return [e1, e2, e3];
}

export interface VoxelProblem {
  nx: number; ny: number; nz: number; h: number;
  /** Voxel height, default h. */
  hz?: number;
  /** Palette index per voxel, -1 empty. */
  mat: Int32Array;
  palette: readonly C6[];
  /** Stiffness multiplier per voxel (default 1). */
  scale?: Float64Array;
  /** Eigenstrain per voxel, 6 each (thermal contraction, inherent strain). */
  eigen?: Float64Array;
  /** Prescribed displacement: NaN = free, 3 per node. */
  fixed: Float64Array;
  /** Nodal forces, 3 per node. */
  force?: Float64Array;
}

export interface VoxelSolution { u: Float64Array; iterations: number; relResidual: number; /** element-mean stress, 6 per voxel */ stress: Float64Array; reaction: Float64Array }

const G = 1 / Math.sqrt(3);
const CORNER = Array.from({ length: 8 }, (_, a) => [a & 1 ? 1 : -1, a & 2 ? 1 : -1, a & 4 ? 1 : -1] as const);

/** Strain (xx yy zz yz xz xy) from the 24 corner displacements at `xi`. */
export function bMatrix(xi: readonly number[], h: number, hz: number): Float64Array {
  const B = new Float64Array(6 * 24);
  for (let a = 0; a < 8; a++) {
    const c = CORNER[a]!;
    const f = (k: number) => 1 + c[k]! * xi[k]!;
    const d = [(c[0] * f(1) * f(2)) / (4 * h), (c[1] * f(0) * f(2)) / (4 * h), (c[2] * f(0) * f(1)) / (4 * hz)];
    const q = 3 * a;
    B[q] = d[0]!; B[24 + q + 1] = d[1]!; B[48 + q + 2] = d[2]!;
    B[72 + q + 1] = d[2]!; B[72 + q + 2] = d[1]!; B[96 + q] = d[2]!; B[96 + q + 2] = d[0]!; B[120 + q] = d[1]!; B[120 + q + 1] = d[0]!;
  }
  return B;
}

/** Everything a solver needs, CPU or GPU. */
export interface Assembly {
  N: number; nn: number; Ke: Float64Array[]; used: Uint8Array; free: Uint8Array; f: Float64Array;
  /** Inverse 3x3 diagonal blocks, 9 per node. */
  D: Float64Array;
  /** y = K x over all dofs, prescribed ones included. */
  apply(x: Float64Array, y: Float64Array): void;
  finish(u: Float64Array): { stress: Float64Array; reaction: Float64Array };
  /** Norm of the load the free dofs feel with the prescribed ones in place. */
  scale: number;
}

export function assembleVoxels(p: VoxelProblem): Assembly {
  const { nx, ny, nz, h } = p, hz = p.hz ?? h, V = h * h * hz;
  const mx = nx + 1, my = ny + 1, nn = mx * my * (nz + 1), N = 3 * nn;
  const gauss = CORNER.map((c) => bMatrix(c.map((v) => v * G), h, hz)), B0 = bMatrix([0, 0, 0], h, hz), wq = V / 8;
  const Ke = p.palette.map((C) => {
    const K = new Float64Array(576);
    for (const B of gauss) {
      const CB = new Float64Array(144);
      for (let i = 0; i < 6; i++) for (let c = 0; c < 24; c++) { let v = 0; for (let j = 0; j < 6; j++) v += C[6 * i + j]! * B[24 * j + c]!; CB[24 * i + c] = v; }
      for (let r = 0; r < 24; r++) for (let c = 0; c < 24; c++) { let v = 0; for (let i = 0; i < 6; i++) v += B[24 * i + r]! * CB[24 * i + c]!; K[24 * r + c] += wq * v; }
    }
    return K;
  });
  const off = CORNER.map((_, a) => (a & 1 ? 1 : 0) + mx * ((a & 2 ? 1 : 0) + my * (a & 4 ? 1 : 0)));
  const els: number[] = [], base: number[] = [];
  for (let c = 0; c < nx * ny * nz; c++) if (p.mat[c]! >= 0) { const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny)); els.push(c); base.push(i + mx * (j + my * k)); }
  const sc = (c: number) => (p.scale ? p.scale[c]! : 1);
  const used = new Uint8Array(N), free = new Uint8Array(N);
  for (const b of base) for (const o of off) for (let d = 0; d < 3; d++) used[3 * (b + o) + d] = 1;
  for (let i = 0; i < N; i++) free[i] = used[i] && Number.isNaN(p.fixed[i]!) ? 1 : 0;
  const ue = new Float64Array(24);
  const applyFull = (x: Float64Array, y: Float64Array) => {
    y.fill(0);
    for (let e = 0; e < els.length; e++) {
      const c = els[e]!, K = Ke[p.mat[c]!]!, s = sc(c), b = base[e]!;
      for (let a = 0; a < 8; a++) { const q = 3 * (b + off[a]!); ue[3 * a] = x[q]!; ue[3 * a + 1] = x[q + 1]!; ue[3 * a + 2] = x[q + 2]!; }
      for (let a = 0; a < 8; a++) {
        const q = 3 * (b + off[a]!);
        for (let d = 0; d < 3; d++) { let v = 0; const r = 24 * (3 * a + d); for (let m = 0; m < 24; m++) v += K[r + m]! * ue[m]!; y[q + d] += s * v; }
      }
    }
  };
  // Right side: forces + eigenstrain loads - K u_fixed.
  const f = new Float64Array(N);
  if (p.force) f.set(p.force);
  if (p.eigen) for (let e = 0; e < els.length; e++) {
    const c = els[e]!, C = p.palette[p.mat[c]!]!, s = sc(c);
    const sig = new Float64Array(6);
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) sig[i] += s * C[6 * i + j]! * p.eigen[6 * c + j]!;
    // Constant stress over the element: the integral of B is the volume times B at the centre.
    for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) { let v = 0; for (let i = 0; i < 6; i++) v += B0[24 * i + 3 * a + d]! * sig[i]!; f[3 * (base[e]! + off[a]!) + d] += V * v; }
  }
  // Block-Jacobi (3x3) preconditioner.
  const D = new Float64Array(9 * nn);
  for (let e = 0; e < els.length; e++) {
    const c = els[e]!, K = Ke[p.mat[c]!]!, s = sc(c);
    for (let a = 0; a < 8; a++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) D[9 * (base[e]! + off[a]!) + 3 * i + j] += s * K[24 * (3 * a + i) + 3 * a + j]!;
  }
  for (let n = 0; n < nn; n++) {
    const q = 9 * n;
    for (let i = 0; i < 3; i++) if (!free[3 * n + i]) for (let j = 0; j < 3; j++) { D[q + 3 * i + j] = i === j ? 1 : 0; D[q + 3 * j + i] = i === j ? 1 : 0; }
    const [a, b, c, d, e, g, hh, k, l] = D.subarray(q, q + 9) as unknown as number[];
    const A = e! * l! - g! * k!, B = g! * hh! - d! * l!, E = d! * k! - e! * hh!, det = a! * A + b! * B + c! * E;
    const inv = [A, c! * k! - b! * l!, b! * g! - c! * e!, B, a! * l! - c! * hh!, c! * d! - a! * g!, E, b! * hh! - a! * k!, a! * e! - b! * d!];
    for (let i = 0; i < 9; i++) D[q + i] = inv[i]! / det;
  }
  const y0 = new Float64Array(N);
  // Scale of the problem: the load the free dofs feel with u held at its prescribed values.
  const u0 = new Float64Array(N); for (let i = 0; i < N; i++) u0[i] = used[i] && !free[i] ? p.fixed[i]! : 0;
  applyFull(u0, y0); let bn = 0; for (let i = 0; i < N; i++) if (free[i]) bn += (f[i]! - y0[i]!) ** 2; bn = Math.sqrt(bn) || 1;
  const finish = (u: Float64Array) => {
    const y = new Float64Array(N);
    applyFull(u, y);
    const reaction = new Float64Array(N); for (let i = 0; i < N; i++) reaction[i] = used[i] && !free[i] ? y[i]! - f[i]! : 0;
    const stress = new Float64Array(6 * nx * ny * nz);
    for (let e = 0; e < els.length; e++) {
      const c = els[e]!, C = p.palette[p.mat[c]!]!, s = sc(c), eps = new Float64Array(6);
      for (let a = 0; a < 8; a++) for (let dd = 0; dd < 3; dd++) { const v = u[3 * (base[e]! + off[a]!) + dd]!; for (let i = 0; i < 6; i++) eps[i] += B0[24 * i + 3 * a + dd]! * v; }
      if (p.eigen) for (let i = 0; i < 6; i++) eps[i] -= p.eigen[6 * c + i]!;
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) stress[6 * c + i] += s * C[6 * i + j]! * eps[j]!;
    }
    return { stress, reaction };
  };
  return { N, nn, Ke, used, free, f, D, apply: applyFull, finish, scale: bn };
}

export function solveVoxels(p: VoxelProblem, opts: { tol?: number; maxIter?: number; x0?: Float64Array } = {}): VoxelSolution {
  const { N, nn, used, free, f, D, apply: applyFull, finish, scale: bn } = assembleVoxels(p);
  const u = new Float64Array(N), y = new Float64Array(N), r = new Float64Array(N);
  for (let i = 0; i < N; i++) u[i] = used[i] && !free[i] ? p.fixed[i]! : free[i] && opts.x0 ? opts.x0[i]! : 0;
  const M = (x: Float64Array, z: Float64Array) => { for (let n = 0; n < nn; n++) for (let i = 0; i < 3; i++) { const q = 9 * n + 3 * i; z[3 * n + i] = free[3 * n + i] ? D[q]! * x[3 * n]! + D[q + 1]! * x[3 * n + 1]! + D[q + 2]! * x[3 * n + 2]! : 0; } };
  const dot = (a: Float64Array, b: Float64Array) => { let s = 0; for (let i = 0; i < N; i++) s += a[i]! * b[i]!; return s; };
  const tol = opts.tol ?? 1e-9, maxIter = opts.maxIter ?? 20000;
  let it = 0, rel = Infinity;
  const z = new Float64Array(N), d = new Float64Array(N), q = new Float64Array(N);
  for (let restart = 0; restart < 4; restart++) {
    applyFull(u, y); for (let i = 0; i < N; i++) r[i] = free[i] ? f[i]! - y[i]! : 0;
    rel = Math.sqrt(dot(r, r)) / bn;
    if (rel <= tol || it >= maxIter) break;
    M(r, z); d.set(z); let rz = dot(r, z);
    while (it < maxIter) {
      applyFull(d, q); for (let i = 0; i < N; i++) if (!free[i]) q[i] = 0;
      const al = rz / dot(d, q);
      for (let i = 0; i < N; i++) { u[i] += al * d[i]!; r[i] -= al * q[i]!; }
      it++;
      if (Math.sqrt(dot(r, r)) / bn <= 0.5 * tol) break;
      M(r, z); const rn = dot(r, z), be = rn / rz; rz = rn;
      for (let i = 0; i < N; i++) d[i] = z[i]! + be * d[i]!;
    }
  }
  return { u, iterations: it, relResidual: rel, ...finish(u) };
}
