// Level 0: what the machine and the geometry say about a program before any physics. Every finding
// names the G-code lines it came from. Limits are the caller's: a missing limit is not checked, and
// the report lists it as unchecked rather than passed.

import type { Beads } from "./beads.js";
import type { Deposit } from "./deposit.js";

export interface Machine {
  /** mm: build volume from the origin. */
  bed?: readonly [number, number, number];
  /** mm^3/s the hot end can melt. */
  maxFlow?: number;
  /** mm/s */
  maxSpeed?: number;
  nozzleDiameter?: number;
  nozzleT?: readonly [number, number];
}

export interface Finding { check: string; worst: number; limit: number; unit: string; /** share of deposited volume affected */ volumeFraction: number; /** first few G-code lines */ lines: number[] }
export interface Feasibility { findings: Finding[]; checked: string[]; unchecked: string[] }

export function feasibility(b: Beads, m: Machine): Feasibility {
  const out: Feasibility = { findings: [], checked: [], unchecked: [] };
  let total = 0; for (let i = 0; i < b.n; i++) total += b.volume[i]!;
  const check = (name: string, unit: string, limit: number | undefined, value: (i: number) => number, above = true) => {
    if (limit === undefined) { out.unchecked.push(name); return; }
    out.checked.push(name);
    let worst = above ? -Infinity : Infinity, v = 0; const lines: number[] = [];
    for (let i = 0; i < b.n; i++) {
      const x = value(i);
      if (above ? x > worst : x < worst) worst = x;
      // NaN is not evidence of passing.
      if (!(above ? x <= limit * (1 + 1e-9) : x >= limit * (1 - 1e-9))) { v += b.volume[i]!; if (lines.length < 5) lines.push(b.line[i]!); }
    }
    if (v > 0) out.findings.push({ check: name, worst, limit, unit, volumeFraction: v / total, lines });
  };
  const len = (i: number) => Math.hypot(b.p[6 * i + 3]! - b.p[6 * i]!, b.p[6 * i + 4]! - b.p[6 * i + 1]!, b.p[6 * i + 5]! - b.p[6 * i + 2]!) * 1e3;
  // Bead averages over each move: peaks inside a move are higher.
  check("flow", "mm3/s", m.maxFlow, (i) => (b.volume[i]! * 1e9) / (b.t1[i]! - b.t0[i]!));
  check("speed", "mm/s", m.maxSpeed, (i) => len(i) / (b.t1[i]! - b.t0[i]!));
  const at = (i: number, k: number, hi: boolean) => (hi ? Math.max : Math.min)(b.p[6 * i + k]!, b.p[6 * i + 3 + k]!) * 1e3;
  (["x", "y", "z"] as const).forEach((a, k) => {
    check(`${a} max`, "mm", m.bed?.[k], (i) => at(i, k, true));
    check(`${a} min`, "mm", m.bed ? 0 : undefined, (i) => at(i, k, false), false);
  });
  check("layer height / nozzle", "-", m.nozzleDiameter && 0.8, (i) => (b.height[i]! * 1e3) / m.nozzleDiameter!);
  check("width / nozzle", "-", m.nozzleDiameter && 2, (i) => (b.width[i]! * 1e3) / m.nozzleDiameter!);
  check("nozzle hot", "C", m.nozzleT?.[1], (i) => b.nozzleT[i]!);
  check("nozzle cold", "C", m.nozzleT?.[0], (i) => b.nozzleT[i]!, false);
  return out;
}

/** Share of the part's volume whose bead has no earlier polymer one bead height beneath it (bridges and
 *  overhangs). Voxels must be no taller than the layers. */
export function unsupported(b: Beads, d: Deposit, solid = 0.25): { fraction: number; mask: Uint8Array } {
  const { nx, ny, nz, h } = d.grid, L = nx * ny, mask = new Uint8Array(L * nz);
  let bad = 0, all = 0;
  for (let c = 0; c < mask.length; c++) if (d.phi[c]! >= solid) {
    all += d.phi[c]!;
    const down = Math.max(1, Math.round(b.height[d.bead[c]!]! / h)), q = c - down * L;
    if (q < 0) continue; // on the bed
    if (d.phi[q]! < solid || d.tFirst[q]! > d.tFirst[c]!) { mask[c] = 1; bad += d.phi[c]!; }
  }
  return { fraction: all > 0 ? bad / all : 0, mask };
}
