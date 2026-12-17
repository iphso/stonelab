import { couponGcode, type Coupon } from "@stonelab/physics/manufacturing/fdm/coupon";

// One beam, 80 x 12 x 4.8 mm, six ways to print it.
const beam: Coupon = { length: 80, width: 12, height: 4.8, layer: 0.3, bead: 0.45, walls: 2, angles: [45, -45], density: 1, skins: 2, speed: 50, nozzleT: 210, bedT: 60, fan: 1 };
const V: [string, Partial<Coupon>][] = [
  ["Solid, beads lengthwise", { angles: [0] }],
  ["Solid, beads ±45°", {}],
  ["Solid, beads crosswise", { angles: [90] }],
  ["40% infill ±45°, 2 walls", { density: 0.4, skins: 3 }],
  ["40% infill 0/90°, 2 walls", { density: 0.4, skins: 3, angles: [0, 90] }],
  ["15% infill ±45°, 5 walls", { density: 0.15, skins: 3, walls: 5 }],
];
export const DESIGN = { length: 0.08, width: 0.012, height: 0.0048 };
export const programs = () => V.map(([name, o]) => ({ name, text: couponGcode({ ...beam, ...o, name }) }));
