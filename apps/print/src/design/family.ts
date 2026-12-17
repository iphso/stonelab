// Brackets across the parameter space, sampled the way our bracket candidate generator samples them:
// two wall mounts, one pin, a load in any direction, biased away from the symmetric push straight down (where the
// answer is the textbook one). Same 100 x 50 x 15 mm box and grid as the named cases, so every case shares a solver.
import { CASES, TOP, type Case } from "./cases.js";
import type { V3 } from "../break/parts.js";

const rand = (s: number) => () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
/** Case number `i` of the family: mounts 10-45 and 55-90 mm apart along the wall (on the 1.25 mm grid), the pin
 *  anywhere along the top 20-80 mm, the load at any angle in the plane plus up to +-0.6 through the thickness. */
export function familyCase(i: number): Case { return draw(rand(1000 + 7919 * i), `f${i}`, `Family ${i}`); }

/** The same distribution with the seed hashed first. familyCase's seeds are a linear function of i and so are the
 *  first draws of the LCG, so f0..f17 sweep the load angle ~19 degrees per case instead of sampling it; h<i> samples. */
export function sampledCase(i: number): Case {
  let x = (i + 0x9e3779b9) >>> 0; x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0; x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0; x = (x ^ (x >>> 16)) >>> 0;
  return draw(rand(x), `h${i}`, `Sample ${i}`);
}

/** A named case (bridge, shelf, knock), f<i> or h<i>; a bare number is f<i>. */
export function caseById(s: string): Case {
  const k = CASES.find((c) => c.id === s); if (k) return k;
  return s.startsWith("h") ? sampledCase(+s.slice(1)) : familyCase(+s.replace(/^f/, ""));
}

function draw(r: () => number, id: string, name: string): Case {
  const g = (v: number) => Math.round(v / 1.25) * 1.25;
  for (let k = 0; k < 7; k++) r();
  const m0 = g(10 + 35 * r()), m1 = g(55 + 35 * r()), px = g(20 + 60 * r()), th = 2 * Math.PI * r(), z = 1.2 * (r() - 0.5);
  const dir: V3 = [+Math.cos(th).toFixed(3), +Math.sin(th).toFixed(3), +z.toFixed(3)];
  return { id, name, load: `pin at ${px} mm, mounts ${m0} / ${m1}, load ${dir.join(", ")}`, mounts: [m0, m1], pin: [px, TOP], dir, rest: false, on: "wall" };
}
