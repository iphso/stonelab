// Shared between the page and the worker.
import type { Material } from "@stonelab/physics/coldplate/conduction";

export type Side = "x-" | "x+" | "y-" | "y+" | "z-" | "z+";

/** Solid materials (room-temperature conductivity, W/(m K)) and the coolant's slot (k from the coolant). */
export const MATERIALS: Material[] = [
  { name: "copper (C110)", k: 390 },
  { name: "aluminium 6061-T6", k: 167 },
  { name: "aluminium 1100", k: 222 },
  { name: "stainless 316", k: 16 },
  { name: "water", k: 0.6 },
];
export const FLUID = 4;
export const SOLIDS = [0, 1, 2, 3];

/** The parametric parallel-channel plate (parallelPlate.ts); lengths in mm. */
export interface PlateProblem {
  kind: "plate";
  nCh: number; wCh: number; wFin: number; hCh: number; lCh: number; base: number; lid: number; sideWall: number; header: number;
  ports: "Z" | "U" | "I";
  metal: number;
  lpm: number; Tin: number;
  power: number; heaterLength: number;
  /** Grid scale: 1 = the validation baseline's reference grid. */
  resolution: number;
}

export interface ImportPart { key: string; name: string; fileName: string; data?: ArrayBuffer; role: "solid" | "coolant"; material: number }

/** Meshes through importPlate; positions in mesh units, except cellSize and stub in mm. */
export interface ImportProblem {
  kind: "import";
  parts: ImportPart[];
  units: "mm" | "m";
  cellSize: number;
  stub: number;
  Tin: number;
  ports: { name: string; side: Side; near: [number, number]; kind: "inlet" | "outlet"; lpm?: number }[];
  heaters: { side: Side; rect?: [number, number, number, number]; power: number }[];
}

export interface Opening { side: Side; area: number; centroid: [number, number]; rect: number[] }
export interface ScanResult { openings: Opening[]; box: number[]; cells: number; leaks: Record<string, number> }

export interface Slice { name: string; unit: string; k: number; z: number; data: Float32Array }

export interface SolveResult {
  cells: number; seconds: number; couplings: number; unsteady?: { steps: number; fluctuation: number }; closure: number;
  /** Pa, °C, °C, K/W, °C, W, m^3/s. */
  dp: number; heaterMax: number; heaterMean: number; resistance: number; outletBulk: number; power: number; flowRate: number;
  /** Per-channel flow / mean, and (max - min) / mean (parametric plate only). */
  channelFlow?: number[]; maldistribution?: number;
  /** Rounded obstacles (pins) in the coolant: cross-sections found and their median diameter in cells. */
  bluff?: { count: number; medianCells: number };
  xf: Float64Array; yf: Float64Array;
  slices: Slice[];
}
