// Brackets to design: two mounts on a wall, one pin. Layouts follow a standard SIMP bracket benchmark, at half its
// 200 x 100 x 30 mm. Part frame: x along the wall, y out from it, z thickness; mm.
import type { TopoOpt, TopoProblem } from "@stonelab/physics/solid/topopt";
import type { Part, V3 } from "../break/parts.js";
export const SIZE: [number, number, number] = [100, 50, 15], H = 1.25, NX = 80, PAD = 5, HALF = 6.25, PIN = 2.5;
export let NY = 40, NZ = 12, TOP = SIZE[1] - PIN;
/** One bracket is worked on at a time (per thread): its height is a multiple of 10 mm and its thickness of 5, so that the grid halves for multigrid. */
export function setBox([, y, z]: V3): void { SIZE[1] = y; SIZE[2] = z; NY = Math.round(y / H); NZ = Math.round(z / H); TOP = y - PIN; }
/** The pin runs through the thickness at `pin` (x, y). Feet that rest stand on a line each: one free to slide, both free to turn, neither can lift. */
export interface Case { id: string; name: string; load: string; mounts: readonly [number, number]; pin: readonly [number, number]; dir: V3; rest: boolean; /** how it is shown: on a floor, or on a wall with the x axis up */ on: "floor" | "wall"; /** default 100 x 50 x 15 mm */ size?: V3; /** default 18 */ grams?: number }
export const CASES: Case[] = [
  { id: "bridge", name: "Bridge", load: "Pushed straight down, standing on two feet", mounts: [15, 85], pin: [50, TOP], dir: [0, -1, 0], rest: true, on: "floor" },
  { id: "shelf", name: "Shelf bracket", load: "Pin pushed down", mounts: [15, 85], pin: [50, TOP], dir: [-1, 0, 0], rest: false, on: "wall" },
  { id: "knock", name: "Shelf bracket, knocked sideways", load: "Pin pushed down and sideways", mounts: [15, 85], pin: [50, TOP], dir: [-0.8, 0, 0.6], rest: false, on: "wall" },
  { id: "asym", name: "Asymmetric bracket", load: "Pin pushed off-axis, mostly down", mounts: [12.5, 75], pin: [65, TOP], dir: [0.05, -0.14, 0.06], rest: false, on: "wall" },
];
export const inPad = (k: Case, x: number, y: number): boolean => (y < PAD && k.mounts.some((m) => Math.abs(x - m) < HALF)) || (Math.abs(y - k.pin[1]) < PAD / 2 && Math.abs(x - k.pin[0]) < HALF);
export function topo(k: Case, o: Pick<TopoProblem, "volume" | "up" | "objective"> & { weld: number }): TopoProblem {
  const n = NX * NY * NZ, mx = NX + 1, my = NY + 1, nn = mx * my * (NZ + 1), keep = new Float64Array(n).fill(NaN), fixed = new Float64Array(3 * nn).fill(NaN), force = new Float64Array(3 * nn);
  for (let c = 0; c < n; c++) if (inPad(k, H * ((c % NX) + 0.5), H * ((Math.floor(c / NX) % NY) + 0.5))) keep[c] = 1;
  const l = Math.hypot(...k.dir), line: number[] = [];
  for (let q = 0; q < nn; q++) {
    const x = H * (q % mx), y = H * (Math.floor(q / mx) % my);
    if (k.rest) { if (y === 0 && k.mounts.includes(x)) { fixed.fill(0, 3 * q + 1, 3 * q + 3); if (x === k.mounts[0]) fixed[3 * q] = 0; } }
    else if (y <= PIN && k.mounts.some((m) => Math.abs(x - m) <= HALF)) fixed.fill(0, 3 * q, 3 * q + 3);
    if (x === k.pin[0] && y === k.pin[1]) line.push(q);
  }
  for (const q of line) k.dir.forEach((d, a) => { force[3 * q + a] = (100 * d) / l / line.length; });
  return { nx: NX, ny: NY, nz: NZ, h: H, keep, fixed, force, E: 3000, nu: 0.35, strength: [55, 55 * o.weld, 55 * o.weld], shear: 1 / Math.sqrt(3), crush: 70, radius: 2.2 * H, volume: o.volume, up: o.up, objective: o.objective };
}
/** Trilinear density (cell-centred, any grid over the box) as a solid: negative inside. */
export function field(rho: ArrayLike<number>, nx = NX, ny = NY, nz = NZ): (x: number, y: number, z: number) => number {
  const hx = SIZE[0] / nx, hy = SIZE[1] / ny, hz = SIZE[2] / nz, cl = (v: number, n: number) => Math.min(n - 1, Math.max(0, v));
  return (x, y, z) => {
    const a = cl(x / hx - 0.5, nx), b = cl(y / hy - 0.5, ny), c = cl(z / hz - 0.5, nz), i = Math.floor(a), j = Math.floor(b), k = Math.floor(c), p = cl(i + 1, nx), q = cl(j + 1, ny), r = cl(k + 1, nz), s = a - i, t = b - j, u = c - k, R = (A: number, B: number, C: number) => rho[A + nx * (B + ny * C)]!;
    return (1 - u) * ((1 - t) * ((1 - s) * R(i, j, k) + s * R(p, j, k)) + t * ((1 - s) * R(i, q, k) + s * R(p, q, k))) + u * ((1 - t) * ((1 - s) * R(i, j, r) + s * R(p, j, r)) + t * ((1 - s) * R(i, q, r) + s * R(p, q, r)));
  };
}
/** Density at `iso` as a part the break page can print and pull. The box keeps every face closed. */
export function part(k: Case, rho: (x: number, y: number, z: number) => number, iso: number): Part {
  const [X, Y, Z] = SIZE;
  return {
    id: k.id, name: k.name, load: k.load, size: [X, Y, Z],
    inside: (x, y, z) => { const b = Math.max(-x, x - X, -y, y - Y, -z, z - Z); return b > 0 ? b : Math.max(inPad(k, x, y) ? -1 : iso - rho(x, y, z), b); },
    grip: ([x, y], h) => {
      const on = (a: number, b: number) => a - b >= -h / 2 - 1e-4 && a - b < h / 2 - 1e-4;
      if (k.rest) { if (y < 0.4) { if (on(x, k.mounts[0])) return [0, 0, 0]; if (on(x, k.mounts[1])) return [null, 0, 0]; } } else if (y <= PIN && k.mounts.some((m) => Math.abs(x - m) <= HALF)) return [0, 0, 0];
      return on(x, k.pin[0]) && on(y, k.pin[1]) ? { dir: k.dir } : undefined;
    },
    pad: ([x, y]) => inPad(k, x, y), speed: 1.2, stop: 12, view: { yaw: 0.45, pitch: 0.25 },
  };
}
/** The design schedule: grow a stiff part, then (for strength) trade it for one that cracks later. */
export async function grow(t: TopoOpt, objective: TopoProblem["objective"], each?: (i: number, r: Awaited<ReturnType<TopoOpt["step"]>>) => void | Promise<void>): Promise<void> {
  const A = objective === "strength" ? 25 : 30;
  t.objective = "stiffness"; for (let i = 0; i < A; i++) { const r = await t.step(0.15); await each?.(i, r); }
  t.objective = objective;
  for (let i = A; i < 120; i++) { if ((i - A) % 25 === 0) t.sharpen(Math.min(8, t.beta * (i > A ? 2 : 1))); const r = await t.step(objective === "strength" ? 0.06 : 0.12); await each?.(i, r); }
}
