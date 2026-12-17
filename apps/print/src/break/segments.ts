import type { Reconstruction } from "@stonelab/physics/manufacturing/fdm/compare";
import type { BreakField } from "@stonelab/physics/manufacturing/fdm/failure";
/** Bead pieces for the renderer, each tied to the element it rides on (layout in protocol.ts). */
export function segments(r: Reconstruction, f: BreakField): Float32Array {
  const b = r.beads, out: number[] = [], elem = new Int32Array(f.mat.length).fill(-1); let e = 0;
  for (let c = 0; c < f.mat.length; c++) if (f.mat[c]! >= 0) elem[c] = e++;
  const at = (x: number, y: number, z: number): number => {
    const i = Math.floor((x - f.origin[0]) / f.h[0]), j = Math.floor((y - f.origin[1]) / f.h[1]), k = Math.floor((z - f.origin[2]) / f.h[2]); let best = -1, bd = Infinity;
    for (let q = -1; q <= 1; q++) for (let p = -1; p <= 1; p++) { const a = i + p, d = j + q; if (a < 0 || d < 0 || k < 0 || a >= f.nx || d >= f.ny || k >= f.nz) continue; const c = a + f.nx * (d + f.ny * k); if (elem[c]! < 0) continue; const w = (x - f.origin[0] - f.h[0] * (a + 0.5)) ** 2 + (y - f.origin[1] - f.h[1] * (d + 0.5)) ** 2; if (w < bd) { bd = w; best = c; } }
    return best;
  };
  for (let i = 0; i < b.n; i++) {
    const o = 6 * i, A = [0, 1, 2].map((k) => b.p[o + k]! * 1e3), B = [0, 1, 2].map((k) => b.p[o + 3 + k]! * 1e3), h = b.height[i]! * 1e3; A[2]! -= h / 2; B[2]! -= h / 2;
    const L = Math.hypot(B[0]! - A[0]!, B[1]! - A[1]!), m = Math.max(1, Math.round(L / 0.6)), ang = Math.atan2(B[1]! - A[1]!, B[0]! - A[0]!);
    for (let q = 0; q < m; q++) {
      const P = A.map((a, k) => a + (q / m) * (B[k]! - a)), Q = A.map((a, k) => a + ((q + 1) / m) * (B[k]! - a)), c = at((P[0]! + Q[0]!) / 2, (P[1]! + Q[1]!) / 2, (P[2]! + Q[2]!) / 2);
      if (c < 0) continue;
      const X = [f.origin[0] + f.h[0] * ((c % f.nx) + 0.5), f.origin[1] + f.h[1] * ((Math.floor(c / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(c / (f.nx * f.ny)) + 0.5)];
      out.push(P[0]!, P[1]!, P[2]!, b.width[i]! * 1e3, Q[0]!, Q[1]!, Q[2]!, h, P[0]! - X[0]!, P[1]! - X[1]!, P[2]! - X[2]!, ang, Q[0]! - X[0]!, Q[1]! - X[1]!, Q[2]! - X[2]!, elem[c]!);
    }
  }
  return new Float32Array(out);
}
