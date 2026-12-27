// WGSL shared between narrowband.ts and shaders.ts (kept apart so neither imports the other).

/** virtualMass fixed point: units per cell of liquid at the seeded density (narrowband.ts). */
export const CELL_MASS_UNITS = 1 << 20;

/** Cells around the virtual region the volume correction leaves alone: the virtual region is
 * at reference density by construction, and the particles next to it under- or over-sample
 * where they meet it -- noise the correction would turn into real volume loss (measured in
 * the prototype: -25% over 3 s of dam break without the gap). */
export const CORRECTION_GAP = 1;

/** Volume-correction support (see CORRECTION_GAP): WGSL for `fn nearVirtual(c) -> bool`,
 * reading `virtualCells` (bound by the caller). */
export const NEAR_VIRTUAL_WGSL = /* wgsl */ `
fn nearVirtual(c: vec3i) -> bool {
  if (!cellInRange(c)) { return false; }
  for (var z = -${CORRECTION_GAP}; z <= ${CORRECTION_GAP}; z = z + 1) {
    for (var y = -${CORRECTION_GAP}; y <= ${CORRECTION_GAP}; y = y + 1) {
      for (var x = -${CORRECTION_GAP}; x <= ${CORRECTION_GAP}; x = x + 1) {
        let q = c + vec3i(x, y, z);
        if (cellInRange(q) && virtualCells[cellIndex(q)] != 0u) { return true; }
      }
    }
  }
  return false;
}`;


/** Volume correction inside the virtual region (shaders.ts volumeCorrectionSource): WGSL for
 * `fn virtualExcess(c) -> f32`, how far over (+) or under (-) a full cell's mass a deep virtual
 * cell holds -- one whose six neighbours are virtual or solid --, past a dead band; 0 elsewhere.
 * Reads `virtualCells` and `virtualMass` (bound by the caller).
 *
 * The region starts at reference density, but its mass moves by forward (scatter) advection,
 * which keeps the total exactly and the density only roughly: under a long-running swell it
 * packs denser, a percent every ~6 s in the open ocean (npm run ocean-drift: the deep cells at
 * 1.055 cells' mass after 48 s at detail 2), and the water's surface sinks to match (-15 to
 * -35 mm against the sea's level by 48-72 s). Here the carried mass is exact, so it is its own
 * density estimate, with none of the particle kernel's noise the gap above keeps out. */
export const VIRTUAL_EXCESS_WGSL = /* wgsl */ `
const VIRTUAL_TOLERANCE: f32 = 0.005;
fn virtualExcess(c: vec3i) -> f32 {
  let id = cellIndex(c);
  if (virtualCells[id] == 0u) { return 0.0; }
  for (var n = 0u; n < 6u; n = n + 1u) {
    var q = c;
    q[n / 2u] = q[n / 2u] + select(-1, 1, (n & 1u) == 1u);
    if (isSolidCell(q)) { continue; }
    if (!cellInRange(q) || virtualCells[cellIndex(q)] == 0u) { return 0.0; }
  }
  let rho = f32(virtualMass[id]) * ${1 / CELL_MASS_UNITS};
  return sign(rho - 1.0) * max(abs(rho - 1.0) - VIRTUAL_TOLERANCE, 0.0);
}`;
