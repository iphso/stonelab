// WGSL shared between narrowband.ts and shaders.ts (kept apart so neither imports the other).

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
