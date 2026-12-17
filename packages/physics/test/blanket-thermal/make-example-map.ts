// Writes fixtures/example_map.{json,bin}: an analytic (R, Z) nuclear-heating map around StoneLab's example vessel, so
// the 2-D thermal tests have a map without a GPU transport run or any device's data. Not a transport result: heating
// falls off as exp(-d / 12 cm) with depth d beyond the example vessel's first wall (model.ts EXAMPLE_SHAPE) and is peaked
// outboard as 1 + 0.3 cos(t). field2d.ts takes only each layer's poloidal shape from a map; the per-layer totals in
// heatingMW (model.ts EXAMPLE_HEATING_MW) set the power.
// Run: npx vite-node test/blanket-thermal/make-example-map.ts   (from packages/physics)
import { writeFileSync } from "node:fs";
import { millerProject } from "../../src/blanket-thermal/geometry.js";
import { EXAMPLE_HEATING_MW, EXAMPLE_SHAPE } from "../../src/blanket-thermal/model.js";

const sh = EXAMPLE_SHAPE, lambda = 0.12, h = 2;
const grid = { r0: Math.round((sh.R0 - sh.a - 1) * 100), z0: -Math.round((sh.kappa * sh.a + 1) * 100), h, nr: 0, nz: 0 };
grid.nr = Math.round((2 * sh.a + 2) * 100 / h);
grid.nz = Math.round(-2 * grid.z0 / h);
const heat = new Float32Array(grid.nr * grid.nz);
for (let j = 0; j < grid.nz; j++) {
  const Z = (grid.z0 + (j + 0.5) * h) / 100;
  for (let i = 0; i < grid.nr; i++) {
    const R = (grid.r0 + (i + 0.5) * h) / 100;
    const er = (R - sh.R0) / sh.a, ez = Z / (sh.kappa * sh.a), rho = Math.hypot(er, ez);
    if (rho < 0.6 || rho > 2) continue; // deep inside the plasma, or far out where the heating is ~0 anyway
    const p = millerProject(sh, R, Z);
    if (p.d < 0) continue;
    heat[j * grid.nr + i] = Math.exp(-p.d / lambda) * (1 + 0.3 * Math.cos(p.t));
  }
}
const out = `${import.meta.dirname}/fixtures/example_map`;
writeFileSync(`${out}.bin`, Buffer.from(heat.buffer));
writeFileSync(`${out}.json`, JSON.stringify({
  source: "analytic example map (make-example-map.ts): exp(-d / 0.12 m) (1 + 0.3 cos t) beyond the Miller boundary",
  shape: sh, grid, units: "heat: arbitrary per map cell (only each layer's poloidal shape is used)",
  heatingMW: EXAMPLE_HEATING_MW,
}, null, 1));
console.log(`wrote ${out}: ${grid.nr} x ${grid.nz} cells of ${h} cm`);
