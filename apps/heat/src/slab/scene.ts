import { C0, EPS0 } from "@stonelab/physics/em/yee";

// The slab page's scene with no GPU: a plane wave along z in a box periodic in x and y and
// absorbing at both z faces, a current sheet, a dielectric slab, two probes. Unit-tested in
// test/slab-scene.test.ts.

export const DX = 1e-3; // m: 1 mm cells
export const LENGTH = 300; // cells along z
export const SOURCE_K = 40;
export const SLAB_START = 140;
export const REFLECT_K = 100; // between the sheet and the slab: incident + reflected
export const TRANSMIT_K = 260; // behind the slab: transmitted

export interface Slab {
  permittivity: number;
  /** cells (mm) */
  thickness: number;
  /** loss tangent at `lossAt` Hz, held in the solver as the conductivity that gives it there */
  lossTangent: number;
  lossAt: number;
}

/** The conductivity the solver uses for the slab's loss (constant over frequency). */
export function slabConductivity(slab: Slab): number {
  return 2 * Math.PI * slab.lossAt * EPS0 * slab.permittivity * slab.lossTangent;
}

/** The longest slab that fits between the reflection probe's side and the transmission probe. */
export const MAX_THICKNESS = TRANSMIT_K - 20 - SLAB_START;

/** Per-cell materials for a box `width` x `width` x LENGTH, (z, y, x), and each cell's material
 * id (1 in the slab) for the renderer. */
export function slabMaterials(slab: Slab | null, width: number) {
  const cells = width * width * LENGTH;
  const permittivity = new Float32Array(cells).fill(1);
  const conductivity = new Float32Array(cells);
  const material = new Float32Array(cells);
  if (slab) {
    const sigma = slabConductivity(slab);
    const end = Math.min(SLAB_START + Math.round(slab.thickness), SLAB_START + MAX_THICKNESS);
    for (let k = SLAB_START; k < end; k++) {
      for (let c = 0; c < width * width; c++) {
        permittivity[c + width * width * k] = slab.permittivity;
        conductivity[c + width * width * k] = sigma;
        material[c + width * width * k] = 1;
      }
    }
  }
  return { permittivity, conductivity, material };
}

/** Thickness (mm) for which the slab is half a wave (transparent) or a quarter (most
 * reflective) thick at frequency f. */
export function waveThickness(permittivity: number, frequency: number, fraction: 0.5 | 0.25): number {
  return (fraction * C0) / (frequency * Math.sqrt(permittivity)) / DX;
}

/** |reflection| from a standing wave's envelope: SWR = max / min, |Gamma| = (SWR - 1) / (SWR + 1). */
export function reflectionFromEnvelope(envelope: ArrayLike<number>, from: number, to: number): number | null {
  let max = 0;
  let min = Infinity;
  for (let k = from; k < to; k++) {
    max = Math.max(max, envelope[k]!);
    min = Math.min(min, envelope[k]!);
  }
  if (!(max > 0) || !Number.isFinite(min)) return null;
  const swr = max / Math.max(min, 1e-30);
  return (swr - 1) / (swr + 1);
}
