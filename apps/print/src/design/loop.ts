// The closed loop: design -> slice -> rebuild from its G-code -> break -> put plastic where it broke, again.
// The optimizer never sees the judge's number, only where the printed part cracked; the judge keeps the best.
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import type { Reconstruction } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakLamina } from "@stonelab/physics/manufacturing/fdm/failure";
import { field, H, NX, NY, NZ, part, SIZE, type Case } from "./cases.js";
import { breakField3, breakIt, PLA_DESIGN, weigh, type Broken } from "./evaluate.js";
import { AXES, type Part, type Program } from "../break/parts.js";
export interface Round { n: number; program: Program; rho: Float32Array; iso: number; part: Part; r: Reconstruction | null; mass: number; broken: Broken; /** geometric mean load over the weld strengths asked, N */ score: number; loads: number[]; cracked: Float64Array }
/** Share of each design cell's printed elements that cracked, spread over `spread` cells. */
export function crackMap(b: { worst: Float32Array; xyz: Float32Array }, pose: Program["pose"], spread = 2): Float64Array {
  const n = NX * NY * NZ, hit = new Float64Array(n), all = new Float64Array(n), ax = AXES[pose];
  for (let e = 0; e < b.worst.length; e++) { const p = [0, 0, 0]; ax.forEach((k, i) => { p[k] = b.xyz[3 * e + i]! - (i < 2 ? 60 : 0); }); const i = Math.floor(p[0]! / H), j = Math.floor(p[1]! / H), k = Math.floor(p[2]! / H); if (i < 0 || j < 0 || k < 0 || i >= NX || j >= NY || k >= NZ) continue; const c = i + NX * (j + NY * k); all[c]!++; if (b.worst[e]! > 1.02) hit[c]! += Math.min(1, b.worst[e]! - 1); }
  const f = Float64Array.from(hit, (v, c) => (all[c]! ? v / all[c]! : 0)), o = new Float64Array(n);
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { let m = 0; for (let z = -spread; z <= spread; z++) for (let y = -spread; y <= spread; y++) for (let x = -spread; x <= spread; x++) { const a = i + x, d = j + y, q = k + z; if (a < 0 || d < 0 || q < 0 || a >= NX || d >= NY || q >= NZ) continue; const w = 1 - Math.hypot(x, y, z) / (spread + 1); if (w > 0) m = Math.max(m, w * f[a + NX * (d + NY * q)]!); } o[i + NX * (j + NY * k)] = m; }
  return o;
}
export const WELDS = [0.4, 0.6, 0.8] as const;
export async function judge(device: GPUDevice, k: Case, rho: Float32Array, program: Program, grams: number, n: number, welds: readonly number[] = WELDS, guess = 0.53): Promise<Round> {
  const F = field(rho), w = weigh((iso) => part(k, F, iso), program, grams, 0.01, guess), all = []; for (const weld of welds) all.push(await breakIt(device, w.part, program, w.r, weld));
  const b = all[welds.indexOf(0.6)] ?? all[0]!, cr = all.map((q) => crackMap(q, program.pose)), { worst: _, xyz: __, ...broken } = b, loads = all.map((q) => q.peak);
  return { n, program, rho, iso: w.iso, part: w.part, r: w.r, mass: w.r.mass * 1e3, broken, loads, score: Math.exp(loads.reduce((s, v) => s + Math.log(v), 0) / loads.length), cracked: cr[0]!.map((_, c) => cr.reduce((s, q) => s + q[c]! / cr.length, 0)) };
}
/** The control: the same loop judged on the shape in solid, uniform plastic, as if it were not printed. */
export async function judgeSolid(device: GPUDevice, k: Case, rho: Float32Array, program: Program, grams: number, n: number): Promise<Round> {
  const F = field(rho), h = [0.6, 0.6, 0.6] as const, d = SIZE.map((v, i) => Math.round(v / h[i]!)) as [number, number, number], [nx, ny, nz] = d, N = nx * ny * nz, v = new Float32Array(N), p0 = part(k, F, 0);
  for (let c = 0; c < N; c++) { const x = h[0] * ((c % nx) + 0.5), y = h[1] * ((Math.floor(c / nx) % ny) + 0.5); v[c] = p0.pad([x, y, 0]) ? 2 : F(x, y, h[2] * (Math.floor(c / (nx * ny)) + 0.5)); }
  const s = Float32Array.from(v).sort(), iso = s[N - Math.min(N, Math.round(grams / PLA_DESIGN.density / (h[0] * h[1] * h[2])))]!, P = part(k, F, iso), mat = Int32Array.from(v, (q) => (q >= iso ? 0 : -1));
  const f = { nx, ny, nz, h: [...h] as [number, number, number], origin: [60, 60, 0] as [number, number, number], mat, angle: new Float32Array(N), phi: new Float32Array(N).fill(1), rho: new Float32Array(N), palette: [breakLamina({ ...PLA_DESIGN, weld: 1 }, 0, 1)], density: PLA_DESIGN.density };
  const b = await breakField3(device, P, "z", f), { worst: _, xyz: __, ...broken } = b;
  return { n, program, rho, iso, part: P, r: null, mass: grams, broken, loads: [b.peak], score: b.peak, cracked: crackMap(b, "z") };
}
/** `t` holds a grown design. Each round: raise the weight where the last print cracked, take `steps` steps.
 *  `printed`: the beads the last print laid (printed.ts), so the steps design against them, not against assumed ones. */
export async function reinforce(t: TopoOpt, first: Round, o: { rounds: number; steps: number; gain: number; share: number; judge(rho: Float32Array, n: number): Promise<Round>; each?(r: Round): void | Promise<void>; printed?(r: Round): TopoOpt["printed"] }): Promise<Round[]> {
  const out = [first]; let last = first, best = first, gain = o.gain, bx = t.x.slice(), bw = t.weight.slice();
  if (o.printed) t.printed = o.printed(first);
  t.objective = "strength"; const e = await t.evaluate(); t.objective = "both"; t.mix = { c: e.compliance, p: e.pnorm!, share: o.share };
  for (let n = 1; n <= o.rounds; n++) {
    for (let c = 0; c < t.n; c++) if (t.weight[c]! > 0) t.weight[c] = Math.min(6, t.weight[c]! * (1 + gain * last.cracked[c]!));
    if (o.printed && n > 1) t.printed = o.printed(last);
    t.sharpen(t.beta); for (let s = 0; s < o.steps; s++) await t.step(0.05);
    last = await o.judge(Float32Array.from(t.forward(t.x).rho), n); out.push(last); await o.each?.(last);
    if (last.score > best.score) { best = last; bx = t.x.slice(); bw = t.weight.slice(); }
    else if (last.score < 0.9 * best.score) { t.x = bx.slice(); t.weight = bw.slice(); last = best; gain *= 0.6; }
  }
  return out;
}
