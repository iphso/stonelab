// A conformal (3-D) blanket design -> its metrics: GPU transport on a ConformalGeometry
// (conformal.ts), then the per-volume quantities. The neutronics are design.ts's; what a
// 3-D build cannot have yet is left out rather than approximated: the (R, Z) maps, the
// 2-D vessel temperatures and the tank tritium transport (all built on the axisymmetric
// tokamak cross-section), and the vessel's peak / average damage factors (ARC's shape).

import type { Neutpack } from "./neutpack.js";
import { REGIONS } from "./geometry.js";
import { GpuTransport, TF_FACE_CM, type GpuTallies } from "./gpu.js";
import { ConformalGeometry } from "./conformal.js";
import { damageFromRates, type DamageSidecar, type VesselDamage } from "./damage.js";
import { DEFAULT_FILL } from "./reference.js";
import { TF_FLUENCE_LIMIT, type Breeder } from "./design.js";

export interface ConformalDesign {
  breeder?: Breeder;
  fusionPowerMW: number;
}

export interface ConformalMetrics {
  histories: number;
  tbr: number;
  tbrErr: number;
  /** Coupled n-gamma heating per layer when `photons`, else local KERMA x photon_factor. */
  heatingMW: Record<string, number>;
  photons: boolean;
  photonHeatingMW: Record<string, number>;
  nuclearMW: number;
  energyMultiplication: number;
  /** Average 14 MeV neutron wall load, MW/m^2. */
  wallLoadMWm2: number;
  wallAreaM2: number;
  volumesM3: Record<string, number>;
  /** Fast (> 0.1 MeV) fluence per FPY averaged over the coil layer's plasma-facing 5 cm. */
  tfFluencePerFpy: number;
  tfRelErr: number;
  tfLifetimeFpy: number;
  fwFastFlux: number;
  damage: VesselDamage | null;
  sourceRate: number;
}

const MEV = 1.602176634e-13;
const FPY_S = 3.15576e7;

export function conformalMetrics(t: GpuTallies, d: ConformalDesign, geom: ConformalGeometry, vols: Record<string, number>, damage: DamageSidecar | null): ConformalMetrics {
  const S = (d.fusionPowerMW * 1e6) / (17.59 * MEV);
  const heatingMW: Record<string, number> = {};
  REGIONS.forEach((r, i) => { if (t.heatingEV[i]! > 0) heatingMW[r] = (t.heatingEV[i]! * S * 1.602176634e-19) / 1e6; });
  const photonHeatingMW: Record<string, number> = {};
  if (t.photons) REGIONS.forEach((r, i) => { if (t.photonHeatingEV[i]! > 0) photonHeatingMW[r] = (t.photonHeatingEV[i]! * S * 1.602176634e-19) / 1e6; });
  const nuclearMW = Object.values(heatingMW).reduce((a, b) => a + b, 0);
  const bi = [REGIONS.indexOf("channel"), REGIONS.indexOf("blanket")];
  const tbr = t.tritium[bi[0]!]! + t.tritium[bi[1]!]!;
  const n = t.batchTBR.length, bm = t.batchTBR.reduce((a, b) => a + b, 0) / n;
  const tbrErr = n > 1 ? Math.sqrt(t.batchTBR.reduce((a, b) => a + (b - bm) ** 2, 0) / (n - 1) / n) : NaN;
  const area = geom.wallArea();
  const vFace = geom.coilFaceVolume(TF_FACE_CM) * 1e6;
  const tfFluencePerFpy = vFace > 0 ? ((t.fastTrackCoil * S) / vFace) * FPY_S : 0;
  const tm = t.batchTF.reduce((a, b) => a + b, 0) / Math.max(1, t.batchTF.length);
  const tfRelErr = t.batchTF.length > 1 && tm > 0
    ? Math.sqrt(t.batchTF.reduce((a, b) => a + (b - tm) ** 2, 0) / (t.batchTF.length - 1) / t.batchTF.length) / tm : NaN;
  const volCm3: Record<string, number> = {};
  for (const [k, v] of Object.entries(vols)) volCm3[k] = v * 1e6;
  return {
    histories: t.histories, tbr, tbrErr, heatingMW, photons: t.photons, photonHeatingMW, nuclearMW,
    energyMultiplication: nuclearMW / (d.fusionPowerMW * (14.06 / 17.59)),
    wallLoadMWm2: (d.fusionPowerMW * (14.06 / 17.59)) / area, wallAreaM2: area, volumesM3: vols,
    tfFluencePerFpy, tfRelErr, tfLifetimeFpy: tfFluencePerFpy > 0 ? TF_FLUENCE_LIMIT / tfFluencePerFpy : Infinity,
    fwFastFlux: (t.fastTrackFw * S) / ((vols.fw ?? 1) * 1e6),
    damage: damage ? damageFromRates(t.dmgEV, t.heAtoms, damage, volCm3, S, DEFAULT_FILL) : null,
    sourceRate: S,
  };
}

/** Runs a conformal design on the GPU. The geometry is built once per surface + build
 * (ConformalGeometry.build) and reused across evaluations. */
export async function evaluateConformal(
  device: GPUDevice, pack: Neutpack, geom: ConformalGeometry, d: ConformalDesign, histories: number,
  onUpdate?: (m: ConformalMetrics) => boolean | void, seed = 1, damage: DamageSidecar | null = null,
): Promise<ConformalMetrics> {
  const vols = geom.volumes();
  const tr = new GpuTransport(device, pack, geom, undefined, undefined, undefined, undefined, damage);
  try {
    const t = await tr.run(histories, seed, onUpdate ? (x) => onUpdate(conformalMetrics(x, d, geom, vols, damage)) : undefined, false);
    return conformalMetrics(t, d, geom, vols, damage);
  } finally {
    tr.destroy();
  }
}
