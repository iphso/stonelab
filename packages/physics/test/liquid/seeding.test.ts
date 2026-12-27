import { describe, expect, it } from "vitest";
import { deepCells } from "../../src/liquid/narrowband.js";
import { gridLayout, liquidCells, SCENES, solidCells, type GridLayout, type Scene } from "../../src/liquid/scene.js";

// The straightforward versions the fast ones replaced: a per-cell test, and a box search.
function liquidReference(scene: Scene, grid: GridLayout): Uint8Array {
  const { dx } = grid;
  const mask = new Uint8Array(grid.numCells);
  const solid = solidCells(scene, grid);
  let c = 0;
  for (let k = 0; k < grid.nz; k++)
    for (let j = 0; j < grid.ny; j++)
      for (let i = 0; i < grid.nx; i++, c++) {
        const [cx, cy, cz] = [(i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx];
        const inLiquid = scene.liquid.some((b) => cx >= b.min[0] && cx < b.max[0] && cy >= b.min[1] && cy < b.max[1] && cz >= b.min[2] && cz < b.max[2]);
        if (inLiquid && !solid[c]) mask[c] = 1;
      }
  return mask;
}

function deepReference(grid: GridLayout, liquid: Uint8Array, solid: Uint8Array, band: number): Uint8Array {
  const { nx, ny, nz } = grid;
  const at = (i: number, j: number, k: number) => i + nx * (j + ny * k);
  const deep = new Uint8Array(grid.numCells);
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        if (!liquid[at(i, j, k)]) continue;
        let near = false;
        for (let c = Math.max(0, k - band); c <= Math.min(nz - 1, k + band) && !near; c++)
          for (let b = Math.max(0, j - band); b <= Math.min(ny - 1, j + band) && !near; b++)
            for (let a = Math.max(0, i - band); a <= Math.min(nx - 1, i + band) && !near; a++) {
              const q = at(a, b, c);
              if (!liquid[q] && !solid[q]) near = true;
            }
        if (!near) deep[at(i, j, k)] = 1;
      }
  return deep;
}

describe("seeding masks", () => {
  for (const key of Object.keys(SCENES) as (keyof typeof SCENES)[]) {
    for (const res of [13, 21]) {
      it(`${key} at ${res} cells/m: fast liquid and deep masks match the reference`, () => {
        // (a full-scale scene, tens of metres across, at its own resolution's share of a tank's 32 cells/m:
        // the same few hundred cells across)
        const own = SCENES[key].build();
        const scene = SCENES[key].build((own.scale ?? 1) > 1 ? (res * own.cellsPerMeter) / 32 : res);
        const grid = gridLayout(scene);
        const liquid = liquidCells(scene, grid);
        expect(liquid).toEqual(liquidReference(scene, grid));
        const solid = solidCells(scene, grid);
        for (const band of [1, 3]) expect(deepCells(grid, liquid, solid, band)).toEqual(deepReference(grid, liquid, solid, band));
      });
    }
  }
});
