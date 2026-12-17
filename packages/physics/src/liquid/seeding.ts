import { deepCells } from "./narrowband.js";
import { gridLayout, liquidCells, PARTICLES_PER_CELL, seedParticles, solidCells, type GridLayout, type Scene } from "./scene.js";

/** A full-FLIP solver's starting particles, seeded on the CPU -- exactly and reproducibly,
 * which the tests and benchmarks rely on. (The narrow band, on the big grids, seeds on the
 * GPU instead: NarrowBand.seed.) */
export interface Seeding {
  positions: Float32Array;
  velocities: Float32Array;
}

/** Seeding in phases: yields a description of the next phase before each, so a caller can let
 * the page repaint in between (buildSimulation); runSeeding just runs them. */
export function* seedingPhases(scene: Scene, grid: GridLayout): Generator<string, Seeding> {
  yield "Finding the liquid";
  const liquid = liquidCells(scene, grid);
  yield "Seeding particles";
  return seedParticles(scene, grid, 1, liquid);
}

export function runSeeding(phases: Generator<string, Seeding>): Seeding {
  for (;;) {
    const next = phases.next();
    if (next.done) return next.value;
  }
}

/** Particles a scene starts with, for sizing buffers before seeding on the GPU: all of the
 * liquid, and the narrow band's share (liquid within `band` cells of air) -- measured on a
 * grid coarse enough to be quick (at most ~2M cells), then scaled: the liquid with the cube
 * of the refinement, the band with its square (it is `band` cells thick along the surface). */
export function estimateParticles(scene: Scene, grid: GridLayout, band: number): { full: number; band: number } {
  const s = Math.max(1, Math.cbrt(grid.numCells / 2e6));
  const coarse = s === 1 ? grid : gridLayout({ ...scene, cellsPerMeter: scene.cellsPerMeter / s });
  const refine = coarse.dx / grid.dx;
  const liquid = liquidCells(scene, coarse);
  let liquidCount = 0;
  for (let c = 0; c < liquid.length; c++) liquidCount += liquid[c]!;
  const full = liquidCount * PARTICLES_PER_CELL * refine ** 3;
  if (band <= 0) return { full, band: full };
  // Band cells at the coarse resolution with a one-cell band, each standing for
  // refine^2 * band fine ones.
  const deep = deepCells(coarse, liquid, solidCells(scene, coarse), 1);
  let surface = 0;
  for (let c = 0; c < liquid.length; c++) surface += liquid[c]! - deep[c]!;
  return { full, band: Math.min(full, surface * PARTICLES_PER_CELL * refine ** 2 * band) };
}
