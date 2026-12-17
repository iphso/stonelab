import { uniformStruct, type KernelSpec } from "webgpu-compute-kit";

// Conservative heat-diffusion step -- ports stonelab.heat.Heat3D.step's
// conductivity/volumetric_heat_capacity path exactly (see heat.py's harmonic-mean
// face-flux stencil): for each cell, the flux into it from each of its 6 neighbors
// is scaled by the harmonic mean of the two cells' conductivities, and the update
// is that divergence times dt, divided by the cell's own heat capacity, plus dt times
// the cell's `source` (K/s; zeros for a pack without one), in heat.py's order.
//
// Boundary condition: INSULATED (zero-gradient / edge-replicate) at the whole
// domain's outer faces -- a neighbor index that would fall outside [0, n) is
// clamped back to the boundary cell's own index instead, which is exactly what
// stonelab.heat._pad_boundary's `np.pad(..., mode="edge")` does on the CPU.
//
// Fixed/driven cells are pinned *after* the stencil, same order as heat.py:
// drivenMask cells (currently only the thermal_wave scenario's oscillating face)
// get `params.drivenValue` (computed on the CPU each substep from the live
// amplitude/period uniforms, then written into this uniform buffer -- see
// solver.ts); every other fixedMask cell (the ~active background) gets
// `params.ambientTemperature`.

/** The diffuse kernel's uniforms; the WGSL struct is generated from this. */
export const DIFFUSE_PARAMS = uniformStruct([
  ["nx", "u32"],
  ["ny", "u32"],
  ["nz", "u32"],
  ["dt", "f32"],
  ["dx", "f32"],
  ["dy", "f32"],
  ["dz", "f32"],
  ["ambientTemperature", "f32"],
  ["drivenValue", "f32"],
] as const);

/** Cells per workgroup along each axis. */
export const DIFFUSE_WORKGROUP = 4;

export const DIFFUSE = {
  label: "diffuse",
  workgroupSize: [DIFFUSE_WORKGROUP, DIFFUSE_WORKGROUP, DIFFUSE_WORKGROUP],
  bindings: {
    params: { uniform: DIFFUSE_PARAMS },
    temperatureIn: { storage: "array<f32>" },
    temperatureOut: { storage: "array<f32>", access: "read_write" },
    conductivity: { storage: "array<f32>" },
    capacity: { storage: "array<f32>" },
    fixedMask: { storage: "array<f32>" },
    drivenMask: { storage: "array<f32>" },
    source: { storage: "array<f32>" },
  },
  preamble: /* wgsl */ `
fn cellIndex(x: u32, y: u32, z: u32) -> u32 {
  return z * params.ny * params.nx + y * params.nx + x;
}

fn clampAxis(v: i32, n: u32) -> u32 {
  return u32(clamp(v, 0, i32(n) - 1));
}

fn harmonicMean(a: f32, b: f32) -> f32 {
  return 2.0 * a * b / max(a + b, 1e-30);
}`,
  body: /* wgsl */ `
if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
  return;
}
let x = gid.x;
let y = gid.y;
let z = gid.z;
let i = cellIndex(x, y, z);

let xm = cellIndex(clampAxis(i32(x) - 1, params.nx), y, z);
let xp = cellIndex(clampAxis(i32(x) + 1, params.nx), y, z);
let ym = cellIndex(x, clampAxis(i32(y) - 1, params.ny), z);
let yp = cellIndex(x, clampAxis(i32(y) + 1, params.ny), z);
let zm = cellIndex(x, y, clampAxis(i32(z) - 1, params.nz));
let zp = cellIndex(x, y, clampAxis(i32(z) + 1, params.nz));

let tCenter = temperatureIn[i];
let kCenter = conductivity[i];

let kXp = harmonicMean(kCenter, conductivity[xp]);
let kXm = harmonicMean(kCenter, conductivity[xm]);
let kYp = harmonicMean(kCenter, conductivity[yp]);
let kYm = harmonicMean(kCenter, conductivity[ym]);
let kZp = harmonicMean(kCenter, conductivity[zp]);
let kZm = harmonicMean(kCenter, conductivity[zm]);

let divergence =
  (kXp * (temperatureIn[xp] - tCenter) - kXm * (tCenter - temperatureIn[xm])) / (params.dx * params.dx) +
  (kYp * (temperatureIn[yp] - tCenter) - kYm * (tCenter - temperatureIn[ym])) / (params.dy * params.dy) +
  (kZp * (temperatureIn[zp] - tCenter) - kZm * (tCenter - temperatureIn[zm])) / (params.dz * params.dz);

var result = tCenter + params.dt * divergence / capacity[i] + params.dt * source[i];

if (drivenMask[i] > 0.5) {
  result = params.drivenValue;
} else if (fixedMask[i] > 0.5) {
  result = params.ambientTemperature;
}

temperatureOut[i] = result;`,
} as const satisfies KernelSpec;
