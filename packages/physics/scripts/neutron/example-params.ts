// The inputs of the OpenMC model of StoneLab's example blanket (validation/neutron_example), taken from the
// TypeScript defaults so the two cannot drift: EXAMPLE_BLANKET's radial build, the box extents BlanketGeometry
// derives from it, and the DT source rings plasmaRings() samples (positions and cumulative weights).
//   npx vite-node scripts/neutron/example-params.ts -- <out.json>      (from packages/physics)
import { writeFileSync } from "node:fs";
import { BlanketGeometry, EXAMPLE_BLANKET, plasmaRings, TF_FACE_CM, TF_HALF_H_CM } from "../../src/neutron/index.js";

const out = process.argv[2] ?? "example_params.json";
const geom = new BlanketGeometry(EXAMPLE_BLANKET);
const rings = plasmaRings(geom);
const w = Array.from(rings.cdf, (c, i) => c - (i ? rings.cdf[i - 1]! : 0));
writeFileSync(out, JSON.stringify({
  params: { ...EXAMPLE_BLANKET },
  boxes: { blanket: geom.blanket, tank: geom.tank, shield: geom.shield, coil: geom.coil },
  tf_face: { cm: TF_FACE_CM, half_h_cm: TF_HALF_H_CM },
  source: { R: Array.from(rings.R), Z: Array.from(rings.Z), w, energy_eV: 14.08e6 },
}, null, 1));
console.log(`wrote ${out}`);
