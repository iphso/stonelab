/** Direct TypeScript port of stonelab.reference.thermal_wave_analytical /
 * thermal_wave_penetration_depth -- the exact closed-form solution for a periodic
 * surface temperature into a semi-infinite solid. Ported (not precomputed and
 * embedded) because it's cheap enough to evaluate live in the browser every frame,
 * which is what makes a real "does the live solver still match ground truth"
 * readout possible without shipping golden data -- see
 * stonelab.export_heatpack's manifest "reference" field for the parameters this
 * takes. */

export interface ThermalWaveParams {
  ambientTemperature: number;
  amplitude: number;
  alpha: number;
  period: number;
}

export function thermalWavePenetrationDepth(alpha: number, period: number): number {
  return Math.sqrt((alpha * period) / Math.PI);
}

/** T(depth, t) = ambient + amplitude * exp(-depth/delta) * cos(omega*t - depth/delta),
 * delta = thermalWavePenetrationDepth(alpha, period), omega = 2*pi/period. `depth` is
 * distance from the driven face (z=0) along the rod's axis, in the same spacing units
 * as the grid (dz=1.0 for the exported thermal_wave scenario, so depth === z). */
export function thermalWaveAnalytical(depth: number, time: number, params: ThermalWaveParams): number {
  const delta = thermalWavePenetrationDepth(params.alpha, params.period);
  const omega = (2 * Math.PI) / params.period;
  return (
    params.ambientTemperature +
    params.amplitude * Math.exp(-depth / delta) * Math.cos(omega * time - depth / delta)
  );
}
