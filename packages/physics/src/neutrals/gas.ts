/** The neutral-gas side of a coupled edge model, as one object: the 2-D grid inside the wall (plus plena, minus baffles),
 * the pumps, the gas species with their temperatures, and the wall albedo each species sees.
 *
 * Species: atoms (D, Franck-Condon temperature) and molecules (D2, AMJUEL's 0.1 eV by default). Every speed, pump rate
 * and pressure derives from the species here; the drivers used to hard-code 3 eV and 0.1 eV in five places.
 *
 * Pumps: a pump is a capture probability (1 - albedo) on a wall area, the same physical opening for every species, so
 * its volumetric speed per species is S = (1 - albedo) A vbar / 4 (pumpSpeed). Geometry pumps with a stated `area`
 * are rescaled to that area (resolvePumpAreas). A floor pump given as a SPEED instead is converted per species, so the
 * stated speed holds for each one. `gain` scales every pump's capture probability (a fuelling/pumping controller). */
import { E_CHARGE } from "../plasma/formulary";
import { contains, polygon, type Polygon2 } from "../numeric/geom2d";
import { NeutralGrid2D } from "./diffusion2d";
import { plateToPolygon, plenumPolygons, pumpAlbedo, resolvePumpAreas, wallFaceArea, type DivertorGeometry } from "./divertor-geometry";

const AMU = 1.66053906660e-27;

export interface GasSpecies {
  name: "atom" | "molecule";
  /** Mass (kg), temperature (eV), hydrogen nuclei per particle. */
  mass: number;
  temp: number;
  nuclei: number;
}

export function meanSpeed(s: GasSpecies): number { return Math.sqrt((8 * s.temp * E_CHARGE) / (Math.PI * s.mass)); }

export interface GasDomainSpec {
  /** Vessel wall contour (closed). */
  wall: { R: number[]; Z: number[] };
  /** Grid cell size (m) and top of the domain (m; a reflecting boundary). */
  res: number;
  zTop: number;
  geometry?: DivertorGeometry;
  /** Albedo of the plain wall (default 1, saturated). */
  albedo?: number;
  /** When the geometry has no pumps: every wall face below z pumps, set by a speed S (m^3/s, the same for each species)
   * or a capture-probability albedo. */
  floorPump?: { z: number; speed?: number; albedo?: number };
  /** Ion mass (amu) and species temperatures (eV). */
  ionMass: number;
  atomTemp?: number;
  moleculeTemp?: number;
}

export class GasDomain {
  readonly grid: NeutralGrid2D;
  readonly geometry: DivertorGeometry;
  readonly plena: Polygon2[];
  readonly atom: GasSpecies;
  readonly molecule: GasSpecies;
  /** Multiplies every pump's capture probability (1 - albedo), capped at 1. */
  gain = 1;
  /** Toroidal area (m^2) of the floor-pump faces (floorPump only). */
  readonly floorArea: number;
  private readonly baseAlbedo: number;

  constructor(readonly spec: GasDomainSpec) {
    const { wall, res } = spec, g = spec.geometry ?? {};
    this.plena = plenumPolygons(g);
    const pR = (g.plena ?? []).flatMap((p) => p.outline.map((x) => x[0])), pZ = (g.plena ?? []).flatMap((p) => p.outline.map((x) => x[1]));
    const R0 = Math.min(...wall.R, ...pR) - res, R1 = Math.max(...wall.R, ...pR) + res, Z0 = Math.min(...wall.Z, ...pZ) - res, Z1 = spec.zTop;
    this.grid = new NeutralGrid2D({ R0, R1, Z0, Z1, nR: Math.round((R1 - R0) / res), nZ: Math.round((Z1 - Z0) / res), wall: polygon(wall.R, wall.Z), additions: this.plena, obstacles: (g.baffles ?? []).map(plateToPolygon) });
    this.geometry = resolvePumpAreas(this.grid, g);
    this.baseAlbedo = spec.albedo ?? 1;
    this.atom = { name: "atom", mass: spec.ionMass * AMU, temp: spec.atomTemp ?? 3, nuclei: 1 };
    this.molecule = { name: "molecule", mass: 2 * spec.ionMass * AMU, temp: spec.moleculeTemp ?? 0.1, nuclei: 2 };
    const fp = spec.floorPump;
    if (this.geometry.pumps?.length && fp) throw new Error("GasDomain: give pumps in the geometry or a floor pump, not both");
    if (fp && (fp.speed === undefined) === (fp.albedo === undefined)) throw new Error("GasDomain: floorPump needs exactly one of speed / albedo");
    this.floorArea = fp ? wallFaceArea(this.grid, (_, Z) => Z < fp.z) : 0;
    if (fp && !(this.floorArea > 0)) throw new Error(`GasDomain: no wall faces below Z ${fp.z}`);
  }

  get fixedPumps(): boolean { return this.spec.floorPump?.speed !== undefined || !!this.geometry.fixedPumps; }

  /** Capture probability of the floor pump for a species (before the gain). */
  private floorCapture(s: GasSpecies): number {
    const fp = this.spec.floorPump!;
    if (fp.albedo !== undefined) return 1 - fp.albedo;
    const c = fp.speed! / ((this.floorArea * meanSpeed(s)) / 4);
    if (c > 1) throw new Error(`GasDomain: a ${fp.speed} m^3/s floor pump on ${this.floorArea.toFixed(2)} m^2 is faster than the ${s.name}s' one-way flux`);
    return c;
  }

  /** Wall albedo (fraction returned) at a face centre, as the species sees it, with the current gain. */
  albedo(s: GasSpecies): (R: number, Z: number) => number {
    if (this.geometry.pumps?.length) return pumpAlbedo(this.geometry, () => this.baseAlbedo, () => this.gain);
    const fp = this.spec.floorPump;
    if (!fp) return () => this.baseAlbedo;
    const cap = this.floorCapture(s);
    return (_R, Z) => (Z < fp.z ? 1 - Math.min(1, cap * this.gain) : this.baseAlbedo);
  }

  /** Largest gain before some pump captures everything. */
  get maxGain(): number {
    const caps = this.geometry.pumps?.length ? this.geometry.pumps.map((p) => 1 - p.albedo) : this.spec.floorPump ? [this.floorCapture(this.atom), this.floorCapture(this.molecule)] : [];
    return caps.length ? 1 / Math.max(1e-9, ...caps) : Infinity;
  }

  /** Nominal volumetric pumping speed (m^3/s) for a species: sum over pumping wall faces of (1 - a) A vbar / 4, with the
   * grid's face areas (after the resolvePumpAreas rescale, so a pump's stated area). The model's effective speed is
   * lower by the diffusion resistance of the half cell in front of each face. */
  pumpSpeed(s: GasSpecies): number {
    const alb = this.albedo(s), v = meanSpeed(s);
    let S = 0;
    this.forEachWallFace((R, Z, A) => { const a = alb(R, Z); if (a < this.baseAlbedo) S += ((1 - a) * A * v) / 4; });
    return S;
  }

  /** Every wall face of the grid: centre (R, Z), toroidal area (m^2), and the cell it belongs to. */
  forEachWallFace(fn: (R: number, Z: number, area: number, cell: number) => void): void {
    const g = this.grid;
    for (let i = 0; i < g.nR; i++) for (let j = 0; j < g.nZ; j++) {
      if (g.index[i * g.nZ + j] < 0) continue;
      for (const [ni, nj, isZ] of [[i - 1, j, 0], [i + 1, j, 0], [i, j - 1, 1], [i, j + 1, 1]] as const) {
        if (ni >= 0 && nj >= 0 && ni < g.nR && nj < g.nZ && g.index[ni * g.nZ + nj] >= 0) continue;
        const fR = isZ ? g.Rc[i] : g.Rc[i] + ((ni - i) * g.dR) / 2, fZ = isZ ? g.Zc[j] + ((nj - j) * g.dZ) / 2 : g.Zc[j];
        fn(fR, fZ, 2 * Math.PI * fR * (isZ ? g.dR : g.dZ), i * g.nZ + j);
      }
    }
  }

  /** Every open cell: index, centre, full-torus volume (m^3). */
  forEachCell(fn: (c: number, R: number, Z: number, V: number) => void): void {
    const g = this.grid;
    for (let i = 0; i < g.nR; i++) for (let j = 0; j < g.nZ; j++) {
      const c = i * g.nZ + j;
      if (g.index[c] >= 0) fn(c, g.Rc[i], g.Zc[j], 2 * Math.PI * g.Rc[i] * g.dR * g.dZ);
    }
  }

  /** Full-torus integral of n w(R, Z) over the open cells (e.g. a loss rate -> particles/s). */
  integrate(n: Float64Array, w: (R: number, Z: number) => number): number {
    let x = 0;
    this.forEachCell((c, R, Z, V) => { const k = w(R, Z); if (k) x += k * n[c] * V; });
    return x;
  }

  /** Volume-weighted mean of n over the open cells where `inside` holds (0 if none). */
  mean(n: Float64Array, inside: (R: number, Z: number) => boolean): number {
    let a = 0, v = 0;
    this.forEachCell((c, R, Z, V) => { if (inside(R, Z)) { a += n[c] * V; v += V; } });
    return v > 0 ? a / v : 0;
  }

  inPlenum(R: number, Z: number): boolean { return this.plena.some((p) => contains(p, R, Z)); }

  /** Inside any pump box (geometry pumps) or within 0.1 m above the floor-pump level. */
  atPump(R: number, Z: number): boolean {
    if (this.geometry.pumps?.length) return this.geometry.pumps.some((p) => R >= p.box[0] && R <= p.box[1] && Z >= p.box[2] && Z <= p.box[3]);
    return this.spec.floorPump ? Z < this.spec.floorPump.z + 0.1 : false;
  }
}
