// Print it, then break it: the judge of every proposal, separate from the optimizer that made it.
import { reconstruct, type Reconstruction } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, breakModel, PLA_BREAK, type BreakField } from "@stonelab/physics/manufacturing/fdm/failure";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { gcode, gripFor, padFor, type Part, type Program, LAYER } from "../break/parts.js";
/** PLA with a limit in compression too: an optimizer would otherwise thin whatever is pushed, for free. 70 MPa is a mid-range value, not a measurement. */
export const PLA_DESIGN = { ...PLA_BREAK, crush: 70 };
export const printed = (p: Part, g: Program): Reconstruction => reconstruct(gcode(p, g), { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 } });
/** The iso-level whose print weighs `grams`. */
export function weigh(make: (iso: number) => Part, g: Program, grams: number, tol = 0.01, guess = 0.55): { part: Part; iso: number; r: Reconstruction } {
  let a = 0.05, b = 0.95, iso = guess, best: { part: Part; iso: number; r: Reconstruction } | null = null, prev: [number, number] | null = null;
  for (let k = 0; k < 8; k++) {
    const part = make(iso), r = printed(part, g), m = r.mass * 1e3;
    if (!best || Math.abs(m - grams) < Math.abs(best.r.mass * 1e3 - grams)) best = { part, iso, r };
    if (Math.abs(m / grams - 1) < tol) break;
    if (m > grams) a = iso; else b = iso;
    const s: number = prev && Math.abs(prev[1] - m) > 1e-6 ? iso + ((grams - m) * (iso - prev[0])) / (m - prev[1]) : iso + (m > grams ? 0.05 : -0.05);
    prev = [iso, m]; iso = s > a && s < b ? s : (a + b) / 2;
  }
  return best!;
}
export interface Broken { weld: number; plane: number; peak: number; at: number; kinetic: number; nE: number; /** cells cracked through across the bead, between beads, between layers */ kind: [number, number, number] }
export async function breakIt(device: GPUDevice, p: Part, g: Program, r: Reconstruction, weld: number, plane = 2, k = 0.5): Promise<Broken & { worst: Float32Array; xyz: Float32Array }> {
  return { ...(await breakField3(device, p, g.pose, breakField(r.deposit, { ...PLA_DESIGN, weld }, { plane }), k)), weld, plane };
}
export async function breakField3(device: GPUDevice, p: Part, pose: Program["pose"], f: BreakField, k = 0.5): Promise<Broken & { worst: Float32Array; xyz: Float32Array }> {
  const s = new GpuFracture(device, breakModel(f, gripFor(p, pose, f.h[0]), padFor(p, pose)), { speed: p.speed * k, ramp: 0.5 / k, damping: 1 });
  let peak = 0, at = 0, work = 0, px = 0, ke = 0;
  while (s.travel < p.stop) {
    for (let i = 0; i < 2; i++) s.step(128);
    const q = (await s.read())!; if (!Number.isFinite(q.held)) throw new Error("diverged");
    work += q.force * (q.travel - px); px = q.travel;
    if (q.held > peak) { peak = q.held; at = q.travel; ke = q.kinetic / work; }
    if (q.held < 0.5 * peak && q.travel > 0.15) break;
  }
  const st = await s.states(), worst = new Float32Array(s.nE), xyz = new Float32Array(3 * s.nE), kind: [number, number, number] = [0, 0, 0];
  for (let e = 0; e < s.nE; e++) {
    const c = s.cell[e]!; xyz.set([f.origin[0] + f.h[0] * ((c % f.nx) + 0.5), f.origin[1] + f.h[1] * ((Math.floor(c / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(c / (f.nx * f.ny)) + 0.5)], 3 * e);
    const q = [st[4 * e]!, st[4 * e + 1]!, st[4 * e + 2]!], m = Math.max(...q); worst[e] = m; if (m > 2) kind[q.indexOf(m)]!++;
  }
  const out = { weld: 1, plane: 0, peak, at, kinetic: ke, nE: s.nE, kind, worst, xyz }; s.destroy(); return out;
}
