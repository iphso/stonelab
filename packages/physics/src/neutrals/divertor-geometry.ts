/**
 * Parametric divertor structures for the 2-D neutral grid: baffle plates and pump openings, as a JSON-able
 * spec, so designs can be scanned before (and swapped for) a machine's real CAD outline.
 *   baffles: straight plates from -> to with a thickness (m); they become obstacles (reflecting unless a pump
 *            covers them). Plates thinner than ~1.5 grid cells may not exclude any cell centre: checked.
 *   pumps:   axis-aligned boxes; every wall face inside a box has that pump's albedo (fraction returned).
 *            `area` (m^2, toroidal) is the pump's real surface: the staircase grid faces in the box are rescaled
 *            to absorb what that area would (resolvePumpAreas), so the pumping speed does not depend on the grid.
 *   plena:   closed outlines of open volumes outside the wall contour (pump plena, ducts); see NeutralGridSpec.additions.
 *   fixedPumps: the pumps are hardware with a set speed: no controller scales them.
 */
import { type Polygon2, polygon } from "../numeric/geom2d";
import { type NeutralGrid2D } from "./diffusion2d";

export interface BafflePlate { from: [number, number]; to: [number, number]; thickness: number; name?: string }
export interface PumpBox { box: [number, number, number, number]; albedo: number; area?: number; name?: string }
export interface Plenum { outline: [number, number][]; name?: string }
export interface DivertorGeometry { baffles?: BafflePlate[]; pumps?: PumpBox[]; plena?: Plenum[]; fixedPumps?: boolean; note?: string }

/** The plate as a rectangle polygon around its centre line. */
export function plateToPolygon(b: BafflePlate): Polygon2 {
  const [x0, y0] = b.from, [x1, y1] = b.to, L = Math.hypot(x1 - x0, y1 - y0);
  if (!(L > 0) || !(b.thickness > 0)) throw new Error(`baffle ${b.name ?? ""}: zero length or thickness`);
  const nx = (-(y1 - y0) / L) * b.thickness / 2, ny = ((x1 - x0) / L) * b.thickness / 2;
  return polygon([x0 + nx, x1 + nx, x1 - nx, x0 - nx], [y0 + ny, y1 + ny, y1 - ny, y0 - ny]);
}

/** Wall albedo: the first pump box containing (R, Z) wins, else `base(R, Z)`. `scale` multiplies every
 * pump's pumping probability (1 - albedo), so a density controller can act on all pumps together. */
export function pumpAlbedo(g: DivertorGeometry, base: (R: number, Z: number) => number, scale: () => number = () => 1) {
  return (R: number, Z: number) => {
    for (const p of g.pumps ?? []) {
      const [r0, r1, z0, z1] = p.box;
      if (R >= r0 && R <= r1 && Z >= z0 && Z <= z1) return 1 - Math.min(1, (1 - p.albedo) * scale());
    }
    return base(R, Z);
  };
}

/** The plena as polygons (NeutralGridSpec.additions). */
export function plenumPolygons(g: DivertorGeometry): Polygon2[] {
  return (g.plena ?? []).map((p) => polygon(p.outline.map((x) => x[0]), p.outline.map((x) => x[1])));
}

/** Toroidal area (m^2) of the grid's wall faces whose centre satisfies `inside`. */
export function wallFaceArea(grid: NeutralGrid2D, inside: (R: number, Z: number) => boolean): number {
  let area = 0;
  for (let i = 0; i < grid.nR; i++) for (let j = 0; j < grid.nZ; j++) {
    if (grid.index[i * grid.nZ + j] < 0) continue;
    for (const [ni, nj, isZ] of [[i - 1, j, 0], [i + 1, j, 0], [i, j - 1, 1], [i, j + 1, 1]] as const) {
      if (ni >= 0 && nj >= 0 && ni < grid.nR && nj < grid.nZ && grid.index[ni * grid.nZ + nj] >= 0) continue;
      const fR = isZ ? grid.Rc[i] : grid.Rc[i] + ((ni - i) * grid.dR) / 2, fZ = isZ ? grid.Zc[j] + ((nj - j) * grid.dZ) / 2 : grid.Zc[j];
      if (inside(fR, fZ)) area += 2 * Math.PI * fR * (isZ ? grid.dR : grid.dZ);
    }
  }
  return area;
}

/** Pumps with a stated `area`: albedo rescaled so (1 - albedo) x grid face area = (1 - albedo) x real area. */
export function resolvePumpAreas(grid: NeutralGrid2D, g: DivertorGeometry): DivertorGeometry {
  if (!g.pumps?.some((p) => p.area !== undefined)) return g;
  return { ...g, pumps: g.pumps.map((p) => {
    if (p.area === undefined) return p;
    const [r0, r1, z0, z1] = p.box, faces = wallFaceArea(grid, (R, Z) => R >= r0 && R <= r1 && Z >= z0 && Z <= z1);
    if (!(faces > 0)) throw new Error(`pump ${p.name ?? ""}: no wall faces inside its box`);
    const absorb = ((1 - p.albedo) * p.area) / faces;
    if (absorb > 1) throw new Error(`pump ${p.name ?? ""}: grid faces (${faces.toFixed(3)} m^2) cannot absorb what ${p.area} m^2 at albedo ${p.albedo} does`);
    return { ...p, albedo: 1 - absorb };
  }) };
}
