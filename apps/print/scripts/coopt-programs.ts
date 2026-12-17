// The 18 print programs of the co-optimisation runs: flat or standing, 1/2/4 walls, three fill patterns, all solid.
import type { Program } from "../src/break/parts";
export const PROGRAMS: Program[] = (["z", "y"] as const).flatMap((pose) => [1, 2, 4].flatMap((walls) => ([[45, -45], [0, 90], [55, -55]] as const).map((a) => ({ name: `${pose === "z" ? "flat" : "standing"}, ${walls} wall${walls > 1 ? "s" : ""}, ${a.join("/")}`, pose, o: { density: 1, walls, skins: 0, angles: [...a] } }))));
