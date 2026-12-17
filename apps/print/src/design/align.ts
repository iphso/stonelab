// Printing that varies across the part: beads laid along each place's own stress, for a flat print.
// The shape is cut at `iso`, solved once under its load (plain plastic, linear), and each cell's larger in-plane
// principal stress gives a direction. Directions are smoothed as doubled angles (a bead at 0 and at 180 deg is the
// same bead) weighted by how hard each cell works, so a lightly loaded corner takes its neighbours' direction.
import { TopoOpt, type Solver } from "@stonelab/physics/solid/topopt";
import { H, NX, NY, NZ, topo, type Case } from "./cases.js";
import type { Program } from "../break/parts.js";

export interface Field { /** deg, in the part frame (x, y), at a point in mm */ at(x: number, y: number, z: number): number; /** per design cell, deg */ deg: Float32Array; /** how hard the place works (smoothed |sigma|, as weighted), at a point */ mag(x: number, y: number, z: number): number }
const kept = new WeakMap<Solver, Map<string, TopoOpt>>();
export async function stressField(k: Case, rho: ArrayLike<number>, solve: Solver, iso = 0.5, reach = 2): Promise<Field> {
  // One solver per case and solve function, warm-started from its last answer (a loop asks every round).
  const key = `${k.id}`, held = kept.get(solve)?.get(key), t = held ?? new TopoOpt(topo(k, { volume: 0.2, up: 2, objective: "stiffness", weld: 0.6 }), solve), n = NX * NY * NZ;
  if (!held) { if (!kept.has(solve)) kept.set(solve, new Map()); kept.get(solve)!.set(key, t); }
  const bin = Float64Array.from({ length: n }, (_, c) => (Number.isNaN(t.p.keep[c]!) ? (rho[c]! >= iso ? 1 : 0) : t.p.keep[c]!));
  t.forward = () => ({ rho: bin, back: (q: Float64Array) => q }); await t.evaluate(false);
  const C = new Float64Array(n), S = new Float64Array(n);
  for (let c = 0; c < n; c++) { if (!bin[c]) continue; const [x, y, v] = t.principal(c), w = Math.abs(v); C[c] = w * (x * x - y * y); S[c] = w * 2 * x * y; }
  const deg = new Float32Array(n), M = new Float32Array(n);
  for (let k2 = 0; k2 < NZ; k2++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    let a = 0, b = 0;
    for (let z = -reach; z <= reach; z++) for (let y = -reach; y <= reach; y++) for (let x = -reach; x <= reach; x++) {
      const p = i + x, q = j + y, r = k2 + z; if (p < 0 || q < 0 || r < 0 || p >= NX || q >= NY || r >= NZ) continue;
      const w = 1 - Math.hypot(x, y, z) / (reach + 1); if (w <= 0) continue; const c = p + NX * (q + NY * r); a += w * C[c]!; b += w * S[c]!;
    }
    deg[i + NX * (j + NY * k2)] = (((0.5 * Math.atan2(b, a) * 180) / Math.PI) + 180) % 180; M[i + NX * (j + NY * k2)] = Math.hypot(a, b);
  }
  const cl = (v: number, m: number) => Math.min(m - 1, Math.max(0, Math.floor(v / H)));
  const ix = (x: number, y: number, z: number) => cl(x, NX) + NX * (cl(y, NY) + NY * cl(z, NZ));
  return { deg, at: (x, y, z) => deg[ix(x, y, z)]!, mag: (x, y, z) => M[ix(x, y, z)]! };
}
/** A flat print whose infill follows `f`, offset by `offs` deg in turn layer by layer. */
export const aligned = (f: Field, walls: number, offs: readonly number[], label: string, turn = 0): Program => ({
  name: `flat, ${walls} wall${walls > 1 ? "s" : ""}, along ${label}${offs.some((v) => v) ? ` ±${Math.max(...offs.map(Math.abs))}` : ""}${turn ? ` turned ${turn}` : ""}`,
  pose: "z", o: { density: 1, walls, skins: 0, angles: offs.map((v) => v + turn), dir: f.at, dirRank: f.mag },
});
