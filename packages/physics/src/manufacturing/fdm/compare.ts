// Several manufacturing programs, one question. Each program is reconstructed, then asked the same load
// case under every scenario of what we do not know. A pair is ranked only when the order holds through
// all of them; otherwise it is reported as undecided.

import type { MeltModel } from "./melt.js";
import { parseGcode } from "./gcode.js";
import { plan } from "./motion.js";
import { extractBeads, type BeadOptions, type Beads } from "./beads.js";
import { deposit, gridFor, type Deposit } from "./deposit.js";
import { feasibility, unsupported, type Feasibility, type Machine } from "./feasibility.js";
import { stiffnessField, weakWelds } from "./effective.js";
import { poseLoad, type Field, type LoadCase, type Response } from "../functional.js";
import type { VoxelProblem, VoxelSolution } from "../../solid/voxel.js";

export interface Material { name: string; E: number; nu: number; density: number }

export interface Reconstruction {
  beads: Beads; deposit: Deposit; duration: number; mass: number; feasibility: Feasibility; unsupported: number;
  /** Share of the commanded plastic in voxels too empty to carry load in the model. */
  dropped: number;
  warnings: string[]; unmodelled: [string, number][];
}

export function reconstruct(text: string, o: { h: number; material: Material; machine?: Machine; beads?: BeadOptions; solid?: number; melt?: MeltModel }): Reconstruction {
  const g = parseGcode(text), p = plan(g), b = extractBeads(g, p.timed, p.duration, o.beads), d = deposit(b, gridFor(b, o.h), { melt: o.melt });
  let lost = 0, all = 0; for (let c = 0; c < d.phi.length; c++) { all += d.phi[c]!; if (d.phi[c]! < (o.solid ?? 0.25)) lost += d.phi[c]!; }
  return { beads: b, deposit: d, duration: p.duration, mass: d.audit.commanded * o.material.density, feasibility: feasibility(b, o.machine ?? {}), unsupported: unsupported(b, d).fraction, dropped: lost / all, warnings: g.warnings, unmodelled: [...g.unmodelled] };
}

/** kappa: weld stiffness over perfect. stretch: printed over commanded thickness, plastic conserved. */
export interface Scenario { kappa: number; stretch: number }
export const SCENARIOS: readonly Scenario[] = [
  { kappa: 1, stretch: 1 }, { kappa: 0.5, stretch: 1 }, { kappa: 1, stretch: 0.92 }, { kappa: 1, stretch: 1.08 }, { kappa: 0.5, stretch: 0.92 }, { kappa: 0.5, stretch: 1.08 },
];

export type Kind = "cantilever" | "bend3" | "tension";

/** Load cases stated on the part's own bounding box (m). `force` in N. Stiffness = force / deflection. */
export function loadCase(f: Field, kind: Kind, force: number): LoadCase {
  const hz = f.hz ?? f.h;
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let c = 0; c < f.mat.length; c++) if (f.mat[c]! >= 0) {
    const i = c % f.nx, k = Math.floor(c / (f.nx * f.ny));
    x0 = Math.min(x0, i); x1 = Math.max(x1, i + 1); z0 = Math.min(z0, k); z1 = Math.max(z1, k + 1);
  }
  const X = (i: number) => f.origin[0] + f.h * i, Z = (k: number) => f.origin[2] + hz * k, I = 1e9;
  const slab = (a: number, b: number, za = -I, zb = I) => ({ min: [X(a), -I, za] as const, max: [X(b), I, zb] as const });
  if (kind === "cantilever") return { hold: [{ box: slab(x0, x0 + 1), u: [0, 0, 0] }], push: [{ box: slab(x1 - 1, x1), force: [0, 0, -force] }] };
  if (kind === "tension") return { hold: [{ box: slab(x0, x0 + 1), u: [0, 0, 0] }], push: [{ box: slab(x1 - 1, x1), force: [force, 0, 0] }] };
  const inset = Math.round(0.05 * (x1 - x0)), m = Math.round((x0 + x1) / 2);
  return {
    hold: [{ box: slab(x0 + inset, x0 + inset + 1, Z(z0), Z(z0)), u: [0, 0, 0] }, { box: slab(x1 - inset - 1, x1 - inset, Z(z0), Z(z0)), u: [null, 0, 0] }],
    push: [{ box: slab(m - 1, m + 1, Z(z1), Z(z1)), force: [0, 0, -force] }],
  };
}

export type Solve = (p: VoxelProblem) => Promise<VoxelSolution>;
export interface Result { scenario: Scenario; stiffness: number; response: Response; field: Field }

export async function evaluate(r: Reconstruction, m: Material, kind: Kind, s: Scenario, solve: Solve, force = 1): Promise<Result> {
  const field = stiffnessField(r.deposit, weakWelds(m.E, m.nu, s.kappa), { stretch: s.stretch });
  const posed = poseLoad(field, loadCase(field, kind, force)), response = posed.respond(await solve(posed.problem));
  const u = response.pushed[0]!, d = kind === "tension" ? u[0] : -u[2];
  return { scenario: s, stiffness: force / d, response, field };
}

/** Is a stiffer than b whatever the unknowns? kappa is a property of the material and printer, so it is
 *  shared; thickness error is per print, so each side takes its worst. `margin` covers the grid: 0.3 mm
 *  voxels gave 3-6 % against 0.15-0.2 mm on the demo beams, in either direction. 0: the order can flip. */
export function verdict(a: readonly Pick<Result, "scenario" | "stiffness">[], b: readonly Pick<Result, "scenario" | "stiffness">[], scale: readonly [number, number] = [1, 1], margin = 0.06): 1 | -1 | 0 {
  let up = true, down = true;
  for (const k of new Set(a.map((r) => r.scenario.kappa))) {
    const A = a.filter((r) => r.scenario.kappa === k).map((r) => r.stiffness * scale[0]), B = b.filter((r) => r.scenario.kappa === k).map((r) => r.stiffness * scale[1]);
    if (!(Math.min(...A) > (1 + margin) * Math.max(...B))) up = false;
    if (!((1 + margin) * Math.max(...A) < Math.min(...B))) down = false;
  }
  return up ? 1 : down ? -1 : 0;
}
