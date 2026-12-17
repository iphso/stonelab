// A saved heating map and a design carrying its per-layer totals (and the map's plasma shape, when it records one):
// "example_map" (make-example-map.ts, analytic) by default.
import { readFileSync } from "node:fs";
import { withDesign, type BlanketThermalDesign } from "../../src/blanket-thermal/model.js";
import type { HeatingMap } from "../../src/blanket-thermal/field2d.js";
import type { MillerShape } from "../../src/blanket-thermal/geometry.js";

export interface MapFixture { map: HeatingMap; design: BlanketThermalDesign; meta: { histories?: number; pageThermal?: { vvMax: number }; heatingMW: Record<string, number>; source: string; shape?: MillerShape } }

export function loadMapFixture(name = "example_map", baseDesign?: BlanketThermalDesign): MapFixture {
  const base = new URL(`./fixtures/${name}`, import.meta.url).pathname;
  const meta = JSON.parse(readFileSync(`${base}.json`, "utf8"));
  const b = readFileSync(`${base}.bin`);
  const data = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  const H = meta.heatingMW;
  const design = withDesign({ ...(meta.shape ? { shape: meta.shape } : {}), heating: { ...(meta.shape ? { shape: meta.shape } : {}), MW: { fw: H.fw, vv_in: H.vv_in, channel: H.channel, be: H.be, vv_out: H.vv_out, blanket: H.blanket }, mode: "total" } }, baseDesign);
  return { map: { data, stride: 1, grid: meta.grid }, design, meta };
}
