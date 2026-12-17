import { float32FromBytes, loadZipPack, PackError } from "webgpu-compute-kit";

/** Mirrors stonelab.export_heatpack's manifest shape exactly (build_thermal_wave_heatpack,
 * build_microwave_heating_heatpack) -- see that module's docstring for the format's rationale
 * (every field float32, including the two masks as 0.0/1.0). The optional `source` field is
 * Heat3D's source term in K/s; a pack without one has none. */
export interface HeatpackFieldSpec {
  path: string;
  dtype: "float32";
  shape: [number, number, number];
}

export interface HeatpackGrid {
  nz: number;
  ny: number;
  nx: number;
  dx: number;
  dy: number;
  dz: number;
}

export interface HeatpackDriving {
  amplitude: number;
  period: number;
  note: string;
}

export interface ThermalWaveReference {
  kind: "thermal_wave_analytical";
  alpha: number;
  period: number;
  amplitude: number;
  ambientTemperature: number;
  penetrationDepth: number;
  axis: "z";
  spacing: number;
  note: string;
}

/** An insulated, EM-heated volume: the heat stored, sum of (T - ambient) * capacity * cellVolume,
 * equals absorbedPower * t (stonelab.export_heatpack.build_microwave_heating_heatpack). */
export interface AbsorbedPowerReference {
  kind: "absorbed_power";
  absorbedPower: number;
  ambientTemperature: number;
  cellVolume: number;
  /** Hz: the EM drive behind `source` (with the optional permittivity / lossTangent fields) */
  frequency?: number;
  /** resonances solvers found for this geometry (the pack's own mode among them) */
  modes?: { solver: string; label: string; frequency: number; q: number | null }[];
  /** where each heated material stops being the solid the model assumes (its `material` index) */
  limits?: { material: string; index: number; celsius: number; what: string }[];
  note: string;
}

export type HeatpackReference = ThermalWaveReference | AbsorbedPowerReference;

export interface HeatpackManifest {
  format: string;
  scenario: string;
  grid: HeatpackGrid;
  dt: number;
  ambientTemperature: number;
  driving: HeatpackDriving;
  fields: Record<string, HeatpackFieldSpec>;
  reference: HeatpackReference;
}

export interface Heatpack {
  manifest: HeatpackManifest;
  /** Field name (e.g. "conductivity", "fixedMask") -> flat (z, y, x) row-major data. */
  fields: Map<string, Float32Array>;
}

const EXPECTED_FORMAT = "stonelab-heatpack-v1";

class HeatpackError extends PackError {}

/** Loads and parses a `.heatpack` (see stonelab.export_heatpack) -- a zip of
 * manifest.json plus one `<field>.f32.bin` per declared field. `source` may be a
 * URL/path (fetched), a Response, or an already-fetched ArrayBuffer. */
export async function loadHeatpack(source: ArrayBuffer | Response | string): Promise<Heatpack> {
  let files: Record<string, Uint8Array>;
  let manifest: HeatpackManifest;
  try {
    ({ manifest, files } = await loadZipPack<HeatpackManifest>(source, { expectedFormat: EXPECTED_FORMAT, what: ".heatpack" }));
  } catch (err) {
    throw new HeatpackError((err as Error).message);
  }

  const fields = new Map<string, Float32Array>();
  const expectedElements = manifest.grid.nz * manifest.grid.ny * manifest.grid.nx;
  for (const [name, spec] of Object.entries(manifest.fields)) {
    const raw = files[spec.path];
    if (!raw) {
      throw new HeatpackError(`.heatpack manifest declares field "${name}" but is missing "${spec.path}"`);
    }
    const floats = float32FromBytes(raw);
    if (floats.length !== expectedElements) {
      throw new HeatpackError(
        `.heatpack field "${name}" has ${floats.length} elements, expected ${expectedElements} ` +
          `(grid ${manifest.grid.nz}x${manifest.grid.ny}x${manifest.grid.nx})`,
      );
    }
    fields.set(name, floats);
  }

  return { manifest, fields };
}

export function requireField(pack: Heatpack, name: string): Float32Array {
  const field = pack.fields.get(name);
  if (!field) {
    throw new HeatpackError(`.heatpack is missing required field "${name}"`);
  }
  return field;
}
