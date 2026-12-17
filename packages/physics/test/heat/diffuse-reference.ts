/** One step of shaders/diffuse.ts on the CPU, in f64 -- written from stonelab.heat.Heat3D.step's
 * conductivity/volumetric_heat_capacity path (harmonic-mean face fluxes, edge-replicated
 * boundary, the source term, driven then fixed cells pinned after the stencil), not from the WGSL. */
export interface DiffuseFields {
  nx: number;
  ny: number;
  nz: number;
  dt: number;
  dx: number;
  dy: number;
  dz: number;
  ambientTemperature: number;
  drivenValue: number;
  conductivity: ArrayLike<number>;
  capacity: ArrayLike<number>;
  fixedMask: ArrayLike<number>;
  drivenMask: ArrayLike<number>;
  /** K/s per cell; omitted means none */
  source?: ArrayLike<number>;
}

const harmonicMean = (a: number, b: number) => (2 * a * b) / Math.max(a + b, 1e-30);

export function diffuseStepReference(f: DiffuseFields, temperatureIn: ArrayLike<number>, temperatureOut: { [i: number]: number }): void {
  const { nx, ny, nz } = f;
  const at = (x: number, y: number, z: number) =>
    Math.min(Math.max(z, 0), nz - 1) * ny * nx + Math.min(Math.max(y, 0), ny - 1) * nx + Math.min(Math.max(x, 0), nx - 1);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = at(x, y, z);
        const t = temperatureIn[i]!;
        const k = f.conductivity[i]!;
        // Flux in through the + face minus flux out through the - face, per axis.
        const axis = (plus: number, minus: number, h: number) =>
          (harmonicMean(k, f.conductivity[plus]!) * (temperatureIn[plus]! - t) - harmonicMean(k, f.conductivity[minus]!) * (t - temperatureIn[minus]!)) / (h * h);
        const divergence =
          axis(at(x + 1, y, z), at(x - 1, y, z), f.dx) + axis(at(x, y + 1, z), at(x, y - 1, z), f.dy) + axis(at(x, y, z + 1), at(x, y, z - 1), f.dz);
        let result = t + (f.dt * divergence) / f.capacity[i]! + f.dt * (f.source ? f.source[i]! : 0);
        if (f.drivenMask[i]! > 0.5) result = f.drivenValue;
        else if (f.fixedMask[i]! > 0.5) result = f.ambientTemperature;
        temperatureOut[i] = result;
      }
    }
  }
}
