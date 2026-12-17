import { sliceGcode, type SliceOptions } from "@stonelab/physics/manufacturing/fdm/slice";

// Part frame: mm, z up as the part is used. A pose maps it onto the bed.
export type V3 = readonly [number, number, number];
export type Grip = readonly [number | null, number | null, number | null] | { readonly dir: V3 };
export interface Part { id: string; name: string; load: string; size: V3; inside(x: number, y: number, z: number): number; /** h: in-plane node spacing, so the pin is one row of nodes (two would stop the part turning on it). */
  grip(p: V3, h: number): Grip | undefined; pad(p: V3): boolean; speed: number; stop: number; view: { yaw: number; pitch: number } }
export interface Program { name: string; pose: keyof typeof AXES; o: Partial<SliceOptions> }

const hypot = Math.hypot, box = (x: number, z: number, x0: number, x1: number, z0: number, z1: number) => Math.max(x0 - x, x - x1, z0 - z, z - z1);
const R = 12, t = 4.2, D = 9.6, cx = t + R, cz = t + R - 1.8, tall = 60;
const hook: Part = {
  id: "hook", name: "Hook", load: "Held at the top, weight pulled down in the hook", size: [2 * (t + R), D, tall],
  inside(x, y, z) {
    const arc = Math.max(Math.abs(hypot(x - cx, z - cz) - R) - t, z - cz), shank = box(x, z, cx - R - t, cx - R + t, cz, tall);
    const tip = Math.min(box(x, z, cx + R - t, cx + R + t, cz, cz + 4), hypot(x - cx - R, z - cz - 4) - t);
    return Math.max(Math.min(arc, shank, tip), -z, -y, y - D);
  },
  grip([x, , z], h) {
    if (z > tall - 8) return [0, 0, 0];
    const r = hypot(x - cx, z - cz);
    return r < R - t + 1 && z < cz && x - cx >= -h / 2 - 1e-4 && x - cx < h / 2 - 1e-4 ? [null, null, -1] : undefined;
  },
  pad: ([x, , z]) => z > tall - 9.5 || (hypot(x - cx, z - cz + R - t) < 2.6 && z < cz),
  speed: 1.2, stop: 12, view: { yaw: 0.45, pitch: 0.25 },
};
const BL = 60, BW = 12, GW = 6, BT = 4.2, fil = 9;
const bar: Part = {
  id: "bar", name: "Test bar", load: "Both ends gripped, pulled apart", size: [BW, BT, BL],
  inside(x, y, z) {
    // Dog bone: width narrows through circular fillets; ends 12 mm long.
    const q = Math.abs(z - BL / 2), s = 30 - 12 - q, ux = Math.abs(x - BW / 2);
    let w = BW / 2; if (s > 0) w = s < Math.sqrt(fil * fil - (fil - (BW - GW) / 2) ** 2) ? GW / 2 + fil - Math.sqrt(fil * fil - (Math.sqrt(fil * fil - (fil - (BW - GW) / 2) ** 2) - s) ** 2) : GW / 2;
    return Math.max(ux - w, q - BL / 2, -y, y - BT);
  },
  grip([, , z]) { return z < 10 ? [0, 0, 0] : z > BL - 10 ? [0, 0, 1] : undefined; },
  pad: ([, , z]) => z < 11.5 || z > BL - 11.5,
  speed: 0.5, stop: 4, view: { yaw: 0.5, pitch: 0.2 },
};
export const PARTS = [hook, bar];
export const PROGRAMS: Record<string, Program[]> = {
  hook: [
    { name: "Standing up, 2 walls, 33% infill", pose: "standing", o: {} },
    { name: "On its side, 2 walls, 33% infill", pose: "flat", o: {} },
    { name: "On its side, 5 walls, 10% infill", pose: "flat", o: { walls: 5, density: 0.1, skins: 2 } },
    { name: "On its side, solid", pose: "flat", o: { density: 1 } },
  ],
  bar: [
    { name: "Standing up, solid", pose: "standing", o: { density: 1, walls: 1 } },
    { name: "Flat, lines across the pull", pose: "flat", o: { density: 1, walls: 1, angles: [0] } },
    { name: "Flat, lines at ±45°", pose: "flat", o: { density: 1, walls: 1, angles: [45, -45] } },
    { name: "Flat, lines along the pull", pose: "flat", o: { density: 1, walls: 1, angles: [90] } },
  ],
};
export const LAYER = 0.3;
const BASE: Omit<SliceOptions, "min" | "max"> = { layer: LAYER, bead: 0.5, walls: 2, angles: [45, -45], density: 1 / 3, skins: 3, speed: 50, nozzleT: 210, bedT: 60, fan: 1, at: [60, 60] };
/** Print axis -> part axis. The hook and bar stand on z and lie flat on y; the brackets are posed by the axis that is up. */
export const AXES = { standing: [0, 1, 2], flat: [0, 2, 1], z: [0, 1, 2], y: [0, 2, 1] } as const;
export function gcode(p: Part, g: Program): string {
  const a = AXES[g.pose], s = a.map((k) => p.size[k]!) as [number, number, number];
  const at = (q: V3) => { const o = [0, 0, 0]; a.forEach((k, i) => { o[k] = q[i]!; }); return o as unknown as V3; };
  return sliceGcode((x, y, z) => p.inside(...at([x, y, z])), { ...BASE, ...g.o, name: `${p.name}: ${g.name}`, min: [0, 0, 0], max: s });
}
/** Bed mm -> part mm (the slicer puts the part's corner at 60, 60). */
export function toPart(pose: Program["pose"], x: V3): V3 { const o = [0, 0, 0]; AXES[pose].forEach((k, i) => { o[k] = x[i]! - (i < 2 ? 60 : 0); }); return o as unknown as V3; }
export function gripFor(p: Part, pose: Program["pose"], h: number) { return (x: V3): Grip | undefined => { const g = p.grip(toPart(pose, x), h); const q = (v: V3 | readonly (number | null)[]) => AXES[pose].map((k) => v[k]!); return g && ("dir" in g ? { dir: q(g.dir) as unknown as V3 } : (q(g) as unknown as Grip)); }; }
export const padFor = (p: Part, pose: Program["pose"]) => (x: V3): boolean => p.pad(toPart(pose, x));
