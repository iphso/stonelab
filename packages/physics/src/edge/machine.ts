/** What the coupled edge model (Sol2D + 2-D neutrals, scripts/exhaust/edge-sol2d.ts) needs to know about a tokamak.
 * Everything else (flux tubes, X-points, core mask, grid extent) is derived from the equilibrium and the wall. */
import { type DivertorGeometry } from "../neutrals/divertor-geometry";

export interface EdgeMachine {
  name: string;
  /** gEQDSK used when the start state does not name one (path relative to packages/physics; a leading "$NAME/" is an
   * environment variable, for public data kept outside the repo: see machinePath). */
  geqdsk?: string;
  /** Wall contour replacing the gEQDSK limiter: a JSON file with r_points / z_points (m), same path rules. */
  wallFile?: string;
  /** Field-line trace direction from the outboard midplane to the simulated (lower outer) target. */
  direction: 1 | -1;
  /** Plasma ion mass (amu), when the start state does not record it. */
  ionMass: number;
  /** Share of P_sep to the simulated divertor, when the start state does not record it. */
  fDiv: number;
  /** Upstream profile for constructing the legs (the state then comes from the start file). */
  lambdaQ: number; majorRadius?: number; minorRadius?: number; pitch?: number;
  /** 2-D neutral grid: cell size (m) and top of the domain (m). */
  neutralRes: number; zTop: number;
  /** Baffles, plena and pumps, when no GEOM file is given. */
  geometry?: DivertorGeometry;
}

/** TCV-X21 reference case (Oliveira et al. 2022 NF 62 096001; data CC-BY-4.0, github.com/SPCData/TCV-X21): shot 65402
 * t = 1 s, LSN Ohmic L-mode, LIUQE equilibrium (psi rescaled by Equilibrium.fromGeqdsk's Ampere check) and the dataset's
 * baffle-free divertor polygon. Simulated target: the LFS floor target (direction +1); LFS tubes reach the floor out to
 * 3.9 cm at the outboard midplane, beyond which field lines end on the outboard wall.
 * Pump: the polygon has no ducts and the turbo pumps sit on the lower lateral ports, so an albedo box on the lower
 * outboard wall stands in for them; its strength is a free parameter (it sets the fuelling throughput and neutral
 * pressure, not the plasma, while n_sep is held by the gas). The dataset's 65402_t1.eqdsk and divertor_polygon.json
 * live in $STONELAB_DATA/tcvx21 (scripts/fetch-data.sh downloads them). */
export const TCV_X21: EdgeMachine = {
  name: "tcv-x21", geqdsk: "$STONELAB_DATA/tcvx21/65402_t1.eqdsk", wallFile: "$STONELAB_DATA/tcvx21/divertor_polygon.json",
  direction: 1, ionMass: 2, fDiv: 0.35, lambdaQ: 6e-3,
  neutralRes: 0.01, zTop: 0.76,
  geometry: {
    note: "stand-in pump on the lower outboard wall (TCV-X21 polygon has no pump ducts)",
    // Box top at Z = -0.605: the old top (-0.55) took in a ~5 mm tile slot (polygon vertices 172-181) that the gas grid
    // opens only at fine resolution, so the pumped flux grew with refinement (2.9 -> 4.5e18 /s, 10 -> 2.5 mm). Below the
    // slot it is grid-converged to +-3%.
    pumps: [{ name: "lower outboard wall, below the tile slot", box: [0.99, 1.14, -0.73, -0.605], albedo: 0.996 }],
    fixedPumps: true,
  },
};

/** Where STONELAB_DATA points when it is unset: <repo>/data/external, as in test/data.ts and scripts/fetch-data.sh. */
const DEFAULT_DATA = new URL("../../../../data/external", import.meta.url).pathname;

/** A machine data path with a leading "$NAME/" resolved from the environment (a clear error if NAME is unset;
 * STONELAB_DATA defaults to <repo>/data/external). */
export function machinePath(p: string): string {
  const m = /^\$([A-Za-z_][A-Za-z0-9_]*)\//.exec(p);
  if (!m) return p;
  const root = process.env[m[1]] ?? (m[1] === "STONELAB_DATA" ? DEFAULT_DATA : undefined);
  if (!root) throw new Error(`set ${m[1]} to the directory holding ${p.slice(m[0].length)}`);
  return `${root}/${p.slice(m[0].length)}`;
}

/** Machines by name. A private build can add its own entries before a driver looks one up. */
export const EDGE_MACHINES: Record<string, EdgeMachine> = { [TCV_X21.name]: TCV_X21 };
