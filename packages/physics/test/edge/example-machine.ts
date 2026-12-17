// StoneLab's example tokamak for the edge tests: the analytic double-null equilibrium in
// ../magnetics/fixtures/geqdsk-example (make_example_geqdsk.py) and a SOL scenario on it, all with
// round parameters of our own (no device's).
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { SolScenario } from "../../src/edge";
import { parseGeqdsk, type Geqdsk } from "../../src/magnetics";

export const exampleGeqdsk = (): Geqdsk => parseGeqdsk(readFileSync(fileURLToPath(new URL("../magnetics/fixtures/geqdsk-example", import.meta.url)), "utf8"));

export const EXAMPLE_SOL: SolScenario = {
  depthsMm: [0.25, 0.5, 1, 1.5, 2, 3, 4, 5],
  lambdaQ: 0.8e-3,
  fDiv: 0.5,
  majorRadius: 4.5,
  minorRadius: 1.2,
  /** B/Bp at the outboard midplane separatrix of the example equilibrium (8.78 T / 1.32 T). */
  pitch: 6.65,
  ionMass: 2.5,
  incidenceDeg: 3,
  nCells: 160,
};
