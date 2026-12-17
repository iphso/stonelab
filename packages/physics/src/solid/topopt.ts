// Topology optimization on the voxel solver: where to put material, knowing how the part will be printed.
//
// Densities -> cone filter -> Heaviside projection -> build filter (Langelaar 2017: a cell can only hold what
// its five neighbours one layer down support, so nothing overhangs past 45 deg) -> SIMP stiffness.
// Objectives, at a plastic budget:
//   stiffness  compliance, the usual one (as in a standard SIMP bracket code), no idea how the part is made;
//   strength   p-norm of gpuFracture.ts's own crack index on the three planes of the print's frame (across the
//              bead, between beads, between layers), so a weak weld is designed around. Beads are taken along
//              the larger in-plane principal stress, refreshed each iteration and held in the derivative.
//              Or, where `printed` says, the beads a print actually laid there: each cell a few laminae (bead
//              angle, strengths, share of the cell), the index the worst of them.
// The optimizer only proposes. What a proposal is worth is measured on its printed part, elsewhere.
// Derivatives are adjoint and checked against differences (test/solid/topopt.test.ts).

import { bMatrix, isotropic, solveVoxels, type VoxelProblem, type VoxelSolution } from "./voxel.js";

type V3 = readonly [number, number, number];
export interface TopoProblem {
  nx: number; ny: number; nz: number; h: number;
  /** 1 solid, 0 void, NaN free. */
  keep: Float64Array;
  /** 3 per node; NaN free. */
  fixed: Float64Array; force: Float64Array;
  E: number; nu: number;
  volume: number;
  /** Axis pointing up in the printer; -1: no build filter. */
  up: 0 | 1 | 2 | -1;
  objective: "stiffness" | "strength" | "both";
  /** Strengths along the bead, between beads, between layers; shear over tensile. */
  strength: V3; shear: number;
  /** Compressive limit along each axis; default none. */
  crush?: number;
  radius: number;
}
export type Solver = (p: VoxelProblem, x0?: Float64Array) => Promise<Pick<VoxelSolution, "u">>;
export const cpuSolver: Solver = async (p, x0) => solveVoxels(p, { tol: 1e-9, maxIter: 20000, x0 });
export const PN = 8, QP = 0.5, EMIN = 1e-3;

export class TopoOpt {
  readonly n: number; objective: TopoProblem["objective"]; x: Float64Array; rho: Float64Array; u: Float64Array; it = 0; penal = 3; beta = 1;
  /** Weight on the crack index per cell: 0 where the part is clamped or pinned (solid by decree, a point load
   *  or a clamp edge there would be all the objective sees); a later stage raises it where the printed part broke. */
  weight: Float64Array;
  /** "both": compliance / c + share * pnorm / p. */
  mix = { c: 1, p: 1, share: 1 };
  angle: Float64Array; index: Float64Array;
  /** The beads actually printed, per cell: laminae ptr[c]..ptr[c+1]-1, each a bead angle in the print plane (rad,
   *  from the first in-plane axis), strengths along the bead, across, between layers (3 per lamina) and its share of
   *  the cell. Cells with none take the assumed beads (local principal stress, p.strength). Held, not refreshed. */
  printed: { ptr: Int32Array; angle: Float64Array; T: Float64Array; w: Float64Array } | null = null;
  private C: Float64Array; private Ke: Float64Array; private B: Float64Array; private dofs: Int32Array; private nb: [Int32Array, Float32Array, Int32Array];
  private lowU: Float64Array; private upp: Float64Array; private x1: Float64Array; private x2: Float64Array;
  constructor(readonly p: TopoProblem, readonly solver: Solver = cpuSolver) {
    const { nx, ny, nz, h } = p, n = (this.n = nx * ny * nz), mx = nx + 1, my = ny + 1;
    this.objective = p.objective; let k = 0, fr = 0; for (const v of p.keep) { if (v === 1) k++; else if (Number.isNaN(v)) fr++; }
    const start = Math.min(1, Math.max(0.05, (p.volume * n - k) / fr));
    this.x = Float64Array.from(p.keep, (v) => (Number.isNaN(v) ? start : v)); this.rho = new Float64Array(n); this.u = new Float64Array(3 * mx * my * (nz + 1));
    this.weight = Float64Array.from(p.keep, (v) => (v === 1 ? 0 : 1)); this.angle = new Float64Array(n); this.index = new Float64Array(n);
    this.C = isotropic(p.E, p.nu); this.B = bMatrix([0, 0, 0], h, h); this.Ke = new Float64Array(576);
    for (let g = 0; g < 8; g++) { const s = 1 / Math.sqrt(3), B = bMatrix([g & 1 ? s : -s, g & 2 ? s : -s, g & 4 ? s : -s], h, h); for (let a = 0; a < 24; a++) for (let b = 0; b < 24; b++) { let v = 0; for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) v += B[24 * i + a]! * this.C[6 * i + j]! * B[24 * j + b]!; this.Ke[24 * a + b] += (v * h ** 3) / 8; } }
    this.dofs = new Int32Array(8 * n);
    for (let c = 0; c < n; c++) { const i = c % nx, j = Math.floor(c / nx) % ny, q = Math.floor(c / (nx * ny)); for (let a = 0; a < 8; a++) this.dofs[8 * c + a] = i + (a & 1) + mx * (j + ((a >> 1) & 1) + my * (q + (a >> 2))); }
    // Cone filter.
    const r = p.radius / h, R = Math.ceil(r), idx: number[] = [], w: number[] = [], ptr = new Int32Array(n + 1);
    for (let c = 0; c < n; c++) {
      const i = c % nx, j = Math.floor(c / nx) % ny, q = Math.floor(c / (nx * ny)), at = idx.length; let s = 0;
      for (let z = Math.max(0, q - R); z <= Math.min(nz - 1, q + R); z++) for (let y = Math.max(0, j - R); y <= Math.min(ny - 1, j + R); y++) for (let x = Math.max(0, i - R); x <= Math.min(nx - 1, i + R); x++) { const d = r - Math.hypot(x - i, y - j, z - q); if (d > 0) { idx.push(x + nx * (y + ny * z)); w.push(d); s += d; } }
      for (let t = at; t < w.length; t++) w[t] = w[t]! / s;
      ptr[c + 1] = idx.length;
    }
    this.nb = [Int32Array.from(idx), Float32Array.from(w), ptr];
    this.x1 = this.x.slice(); this.x2 = this.x.slice(); this.lowU = new Float64Array(n); this.upp = new Float64Array(n);
  }
  /** Design -> density, and the chain back. */
  forward(x: Float64Array): { rho: Float64Array; back(g: Float64Array): Float64Array } {
    const { n, p, beta } = this, [idx, w, ptr] = this.nb, eta = 0.5, t0 = Math.tanh(beta * eta), den = t0 + Math.tanh(beta * (1 - eta));
    const f = new Float64Array(n), pr = new Float64Array(n), dp = new Float64Array(n);
    for (let c = 0; c < n; c++) { let s = 0; for (let t = ptr[c]!; t < ptr[c + 1]!; t++) s += w[t]! * x[idx[t]!]!; f[c] = s; const th = Math.tanh(beta * (s - eta)); pr[c] = (t0 + th) / den; dp[c] = (beta * (1 - th * th)) / den; }
    for (let c = 0; c < n; c++) if (!Number.isNaN(p.keep[c]!)) { pr[c] = p.keep[c]!; dp[c] = 0; }
    const am = p.up < 0 ? null : this.build(pr), rho = am ? am.out : pr;
    return { rho, back: (g) => { const a = am ? am.back(g) : g, o = new Float64Array(n); for (let c = 0; c < n; c++) { const v = a[c]! * dp[c]!; if (v !== 0) for (let t = ptr[c]!; t < ptr[c + 1]!; t++) o[idx[t]!] += w[t]! * v; } return o; } };
  }
  /** Langelaar's filter: out = smin(in, smax of the five cells below). */
  private build(a: Float64Array): { out: Float64Array; back(g: Float64Array): Float64Array } {
    const { nx, ny, nz, up } = this.p, D = [nx, ny, nz], S = [1, nx, nx * ny], u = up as 0 | 1 | 2, s1 = (u + 1) % 3, s2 = (u + 2) % 3, P = 40, Q = P + Math.log(5) / Math.log(0.5), eps = 1e-4, n = this.n;
    const out = a.slice(), sup = new Float64Array(n);
    const each = (k: number, f: (c: number, i: number, j: number) => void) => { for (let j = 0; j < D[s2]!; j++) for (let i = 0; i < D[s1]!; i++) f(k * S[u]! + i * S[s1]! + j * S[s2]!, i, j); };
    const below = (c: number, i: number, j: number, f: (b: number) => void) => { const b = c - S[u]!; f(b); if (i > 0) f(b - S[s1]!); if (i + 1 < D[s1]!) f(b + S[s1]!); if (j > 0) f(b - S[s2]!); if (j + 1 < D[s2]!) f(b + S[s2]!); };
    for (let k = 1; k < D[u]!; k++) each(k, (c, i, j) => {
      let s = 0; below(c, i, j, (b) => { s += Math.max(0, out[b]!) ** P; }); sup[c] = s;
      const m = s > 1e-150 ? s ** (1 / Q) : 0, d = a[c]! - m; out[c] = 0.5 * (a[c]! + m - Math.sqrt(d * d + eps) + Math.sqrt(eps));
    });
    return { out, back: (g) => {
      const G = g.slice(), o = new Float64Array(n);
      for (let k = D[u]! - 1; k >= 1; k--) each(k, (c, i, j) => {
        const s = sup[c]!, m = s > 1e-150 ? s ** (1 / Q) : 0, d = a[c]! - m, r = d / Math.sqrt(d * d + eps);
        o[c] = G[c]! * 0.5 * (1 - r); const t = G[c]! * 0.5 * (1 + r);
        if (s > 1e-150 && t !== 0) { const q = (t * (P / Q) * m) / s; below(c, i, j, (b) => { G[b] += q * Math.max(0, out[b]!) ** (P - 1); }); }
      });
      each(0, (c) => { o[c] = G[c]!; });
      return o;
    } };
  }
  private problem(force: Float64Array, hold: boolean): VoxelProblem {
    const { nx, ny, nz, h, fixed } = this.p, scale = Float64Array.from(this.rho, (r) => EMIN + (1 - EMIN) * Math.max(0, r) ** this.penal);
    return { nx, ny, nz, h, mat: new Int32Array(this.n), palette: [this.C], scale, fixed: hold ? fixed : Float64Array.from(fixed, (v) => (Number.isNaN(v) ? NaN : 0)), force };
  }
  /** u_e^T Ke v_e. */
  // Scratch for the per-cell kernels below (they run n times per evaluation; allocating there is most of the cost).
  private sa = new Float64Array(24); private sb = new Float64Array(24); private se = new Float64Array(6); private ss = new Float64Array(6); private sf = [new Float64Array(3), new Float64Array(3), new Float64Array(3)]; private sd = new Float64Array(6);
  private pair(u: Float64Array, v: Float64Array, c: number): number {
    const a = this.sa, b = this.sb; for (let k = 0; k < 8; k++) { const q = 3 * this.dofs[8 * c + k]!; for (let d = 0; d < 3; d++) { a[3 * k + d] = u[q + d]!; b[3 * k + d] = v[q + d]!; } }
    let s = 0; for (let r = 0; r < 24; r++) { let t = 0; for (let m = 0; m < 24; m++) t += this.Ke[24 * r + m]! * b[m]!; s += a[r]! * t; } return s;
  }
  /** Solid-material stress at a cell's centre, xx yy zz yz xz xy. Scratch: valid until the next call. */
  private stress(u: Float64Array, c: number): Float64Array {
    const e = this.se.fill(0), s = this.ss.fill(0); for (let k = 0; k < 8; k++) { const q = 3 * this.dofs[8 * c + k]!; for (let d = 0; d < 3; d++) for (let i = 0; i < 6; i++) e[i] += this.B[24 * i + 3 * k + d]! * u[q + d]!; }
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) s[i] += this.C[6 * i + j]! * e[j]!; return s;
  }
  /** Larger in-plane (x, y) principal stress of a cell at the last solve: direction and signed value. */
  principal(c: number): [number, number, number] {
    const s = this.stress(this.u, c), a = s[0]!, b = s[1]!, d = s[5]!, m = (a + b) / 2, R = Math.hypot((a - b) / 2, d), neg = Math.abs(m - R) > Math.abs(m + R), t = 0.5 * Math.atan2(2 * d, a - b) + (neg ? Math.PI / 2 : 0);
    return [Math.cos(t), Math.sin(t), neg ? m - R : m + R];
  }
  /** Print axes of a cell: bead, across, up. */
  private frame(a: number): Float64Array[] {
    const u = Math.max(0, this.p.up) === 0 && this.p.up < 0 ? 2 : this.p.up, s1 = (u + 1) % 3, s2 = (u + 2) % 3, f = this.sf; for (const r of f) r.fill(0);
    f[0]![s1] = Math.cos(a); f[0]![s2] = Math.sin(a); f[1]![s1] = -Math.sin(a); f[1]![s2] = Math.cos(a); f[2]![u] = 1; return f;
  }
  /** Objective at the current x (this.rho set), its derivative in density. `turn` refreshes bead angles. */
  async evaluate(turn = true): Promise<{ value: number; compliance: number; worst: number; pnorm?: number; g: Float64Array }> {
    const { n, p, penal } = this, fw = this.forward(this.x); this.rho = fw.rho;
    this.u = (await this.solver(this.problem(p.force, true), this.u)).u; const u = this.u;
    let comp = 0; for (let i = 0; i < u.length; i++) comp += p.force[i]! * u[i]!;
    const dk = (c: number) => (1 - EMIN) * penal * Math.max(0, this.rho[c]!) ** (penal - 1), g = new Float64Array(n);
    // The crack index everywhere (also in stiffness mode: it is what the picture shows).
    const idx = [[0, 5, 4], [5, 1, 3], [4, 3, 2]]; // Voigt slot of sigma_ij
    let sum = 0, worst = 0; const tv = new Float64Array(3), rhs = new Float64Array(u.length), strong = this.objective !== "stiffness", PP: [number, Float64Array, Float64Array][] = [];
    for (let c = 0; c < n; c++) {
      const r = Math.max(0, this.rho[c]!); if (r < 1e-3 || this.weight[c] === 0) { this.index[c] = 0; continue; }
      const s = this.stress(u, c), M = (i: number, j: number) => s[idx[i]![j]!]!;
      if (turn) { const q = p.up < 0 ? 2 : p.up, s1 = (q + 1) % 3, s2 = (q + 2) % 3, a = M(s1, s1), b = M(s2, s2), d = M(s1, s2), m = (a + b) / 2, R = Math.hypot((a - b) / 2, d); let t = 0.5 * Math.atan2(2 * d, a - b); if (Math.abs(m - R) > Math.abs(m + R)) t += Math.PI / 2; this.angle[c] = t; }
      const kappa = (1 / p.shear) ** 2, ds = this.sd.fill(0), t = tv, pr = this.printed, g0 = pr ? pr.ptr[c]! : 0, g1 = pr ? pr.ptr[c + 1]! : 0; let best = 0, mine = 0, dr = 0;
      for (let L = g0; L < Math.max(g1, g0 + 1); L++) {
        const own = g1 > g0, F = this.frame(own ? pr!.angle[L]! : this.angle[c]!), T: V3 = own ? [pr!.T[3 * L]!, pr!.T[3 * L + 1]!, pr!.T[3 * L + 2]!] : p.strength, share = own ? pr!.w[L]! : 1;
        for (let i = 0; i < 3; i++) {
          const f = F[i]!; for (let a = 0; a < 3; a++) t[a] = f[0]! * M(a, 0) + f[1]! * M(a, 1) + f[2]! * M(a, 2);
          const nn = t[0]! * f[0]! + t[1]! * f[1]! + t[2]! * f[2]!, tt = t[0]! ** 2 + t[1]! ** 2 + t[2]! ** 2, ten = Math.max(0, nn);
          if (p.crush && nn < 0) {
            const q = r ** QP * (-nn / p.crush); if (q > best) best = q;
            if (strong) { const v = share * (this.weight[c]! * q) ** PN; mine += v; dr += (PN * v * QP) / r; const k = (PN * v) / nn; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) ds[idx[a]![b]!]! += k * f[a]! * f[b]!; }
          }
          const sh = Math.max(0, tt - nn * nn), phi = Math.sqrt(ten * ten + kappa * sh) / T[i]!, rel = r ** QP * phi; if (rel > best) best = rel;
          if (!strong || phi < 1e-12) continue;
          const W = this.weight[c]!, v = share * (W * rel) ** PN; mine += v; dr += (PN * v * QP) / r;
          // d v / d sigma: phi^2 T^2 = ten^2 + kappa (t.t - nn^2).
          const k = (PN * v) / (phi * phi) / (2 * T[i]! ** 2), dn = 2 * ten - 2 * kappa * nn;
          for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) ds[idx[a]![b]!] += k * (dn * f[a]! * f[b]! + 2 * kappa * t[a]! * f[b]!);
        }
      }
      this.index[c] = best; if (best > worst) worst = best;
      if (strong && mine > 0) { sum += mine; g[c] = dr; PP.push([c, ds.slice(), s.slice()]); }
    }
    if (!strong) { for (let c = 0; c < n; c++) g[c] = -dk(c) * this.pair(u, u, c); return { value: comp, compliance: comp, worst, g: fw.back(g) }; }
    const value = sum ** (1 / PN), pre = value / (PN * sum);
    for (const [c, ds] of PP) { g[c] *= pre; const t = new Float64Array(6); for (let j = 0; j < 6; j++) for (let i = 0; i < 6; i++) t[j] += pre * ds[i]! * this.C[6 * i + j]!; for (let k = 0; k < 8; k++) { const q = 3 * this.dofs[8 * c + k]!; for (let d = 0; d < 3; d++) { let v = 0; for (let j = 0; j < 6; j++) v += this.B[24 * j + 3 * k + d]! * t[j]!; rhs[q + d] += v; } } }
    let rm = 0; for (const v of rhs) rm = Math.max(rm, Math.abs(v)); const lam = (await this.solver(this.problem(rhs.map((v) => v / rm), false))).u;
    for (let c = 0; c < n; c++) g[c] -= dk(c) * rm * this.pair(lam, u, c);
    const { c: c0, p: p0, share } = this.mix;
    if (this.objective === "both") for (let c = 0; c < n; c++) g[c] = (share / p0) * g[c]! - (dk(c) * this.pair(u, u, c)) / c0;
    return { value: this.objective === "both" ? comp / c0 + (share * value) / p0 : value, compliance: comp, worst, pnorm: value, g: fw.back(g) };
  }
  /** One MMA step (Svanberg 1987) with the single plastic constraint, its dual solved by bisection. */
  async step(move = 0.15): Promise<{ value: number; compliance: number; worst: number; volume: number; change: number }> {
    const { n, p } = this, e = await this.evaluate(), fw = this.forward(this.x); let vol = 0; for (let c = 0; c < n; c++) vol += this.rho[c]! / n;
    const dv = fw.back(new Float64Array(n).fill(1 / n / p.volume)), g0 = vol / p.volume - 1; let gm = 0; for (const v of e.g) gm = Math.max(gm, Math.abs(v)); gm ||= 1;
    const lo = new Float64Array(n), hi = new Float64Array(n), P0 = new Float64Array(n), Q0 = new Float64Array(n), P1 = new Float64Array(n), Q1 = new Float64Array(n); let r1 = g0;
    for (let c = 0; c < n; c++) {
      const x = this.x[c]!; if (!Number.isNaN(p.keep[c]!)) continue;
      if (this.it < 2) { this.lowU[c] = x - 0.5; this.upp[c] = x + 0.5; } else { const z = (x - this.x1[c]!) * (this.x1[c]! - this.x2[c]!), q = z < 0 ? 0.7 : z > 0 ? 1.2 : 1, a = Math.min(10, Math.max(0.01, (this.x1[c]! - this.lowU[c]!) * q)), b = Math.min(10, Math.max(0.01, (this.upp[c]! - this.x1[c]!) * q)); this.lowU[c] = x - a; this.upp[c] = x + b; }
      const L = this.lowU[c]!, U = this.upp[c]!; lo[c] = Math.max(0, x - move, L + 0.1 * (x - L)); hi[c] = Math.min(1, x + move, U - 0.1 * (U - x));
      const a = e.g[c]! / gm, b = dv[c]!, pl = (v: number) => Math.max(v, 0), eps = 1e-5 / (U - L);
      P0[c] = (U - x) ** 2 * (1.001 * pl(a) + 0.001 * pl(-a) + eps); Q0[c] = (x - L) ** 2 * (0.001 * pl(a) + 1.001 * pl(-a) + eps); P1[c] = (U - x) ** 2 * pl(b); Q1[c] = (x - L) ** 2 * pl(-b); r1 -= P1[c]! / (U - x) + Q1[c]! / (x - L);
    }
    const at = (l: number, o: Float64Array): number => { let s = r1; for (let c = 0; c < n; c++) { if (!Number.isNaN(p.keep[c]!)) { o[c] = this.x[c]!; continue; } const a = Math.sqrt(P0[c]! + l * P1[c]!), b = Math.sqrt(Q0[c]! + l * Q1[c]!), L = this.lowU[c]!, U = this.upp[c]!, v = Math.min(hi[c]!, Math.max(lo[c]!, (L * a + U * b) / (a + b))); o[c] = v; s += P1[c]! / (U - v) + Q1[c]! / (v - L); } return s; };
    const o = new Float64Array(n); let a = 0, b = 1; if (at(0, o) > 0) { while (at(b, o) > 0 && b < 1e9) b *= 4; for (let k = 0; k < 60; k++) { const m = (a + b) / 2; if (at(m, o) > 0) a = m; else b = m; } at(b, o); }
    let change = 0; for (let c = 0; c < n; c++) change = Math.max(change, Math.abs(o[c]! - this.x[c]!));
    this.x2 = this.x1; this.x1 = this.x; this.x = o; this.it++;
    return { value: e.value, compliance: e.compliance, worst: e.worst, volume: vol, change };
  }
  /** Sharper projection; the asymptotes restart. */
  sharpen(beta: number): void { this.beta = beta; this.it = 0; this.x1 = this.x.slice(); this.x2 = this.x.slice(); }
}

/** Face-connected cells of rho >= t reachable from `seed`; everything else dropped (an island rule). */
export function connected(rho: Float64Array, nx: number, ny: number, nz: number, t: number, seed: (c: number) => boolean): Uint8Array {
  const n = nx * ny * nz, on = new Uint8Array(n), st: number[] = []; for (let c = 0; c < n; c++) if (rho[c]! >= t && seed(c)) { on[c] = 1; st.push(c); }
  while (st.length) { const c = st.pop()!, i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny)); for (const [ok, q] of [[i > 0, c - 1], [i + 1 < nx, c + 1], [j > 0, c - nx], [j + 1 < ny, c + nx], [k > 0, c - nx * ny], [k + 1 < nz, c + nx * ny]] as [boolean, number][]) if (ok && !on[q] && rho[q]! >= t) { on[q] = 1; st.push(q); } }
  return on;
}
