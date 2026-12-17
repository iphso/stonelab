// One blanket design -> its metrics: GPU transport (TBR, heating, map, fast flux),
// then the fast thermal tier (thermal.ts), the 2-D vessel temperatures and the tank's tritium
// transport (tritium.ts: k-epsilon RANS tank flow, cached per tank geometry).
// Everything a simulator page shows comes from here.

import type { Neutpack } from "./neutpack.js";
import { BlanketGeometry, REGIONS, type BlanketParams } from "./geometry.js";
import { GpuTransport, TF_FACE_CM, TF_HALF_H_CM, type GpuTallies, type MapGrid, type PortSpec } from "./gpu.js";
import { millerArea, vvThermal, FLIBE, propsAt, type FlibeProps, type ThermalResult } from "./thermal.js";
import { COOLANTS, type CoolantName } from "../thermal/materials.js";
import { FLIBE_SOLUBILITY, tritiumField, type TankFlowModel, type TankLayout, type TritiumResult } from "./tritium.js";
import { damageFromRates, type DamageSidecar, type VesselDamage } from "./damage.js";
import { DEFAULT_FILL } from "./reference.js";
import { computeActivation, type ActivationResult, type ActivationSidecar } from "./activation.js";
import { evaluate2D, massFlowForVelocity, withDesign, type Field2DResult } from "../blanket-thermal/index.js";

/** Breeder concepts (as in the OpenMC blanket model): what fills the bulk blanket and
 * the VV channel, and the coolant the thermal models use for each. Tritium transport in
 * the tank is modelled for FLiBe only. */
export const BREEDERS = {
  flibe: { label: "FLiBe", li6Pct: 90, channel: "romatoski2017", bulk: "romatoski2017", tritium: true },
  flinak: { label: "FLiNaK", li6Pct: 90, channel: "flinak", bulk: "flinak", tritium: false },
  pbli: { label: "PbLi", li6Pct: 90, channel: "pbli", bulk: "pbli", tritium: false },
  li: { label: "Lithium", li6Pct: 7.5, channel: "lithium", bulk: "lithium", tritium: false },
  hcpb: { label: "He-cooled pebble bed", li6Pct: 60, channel: "helium8mpa", bulk: "helium8mpa", tritium: false },
} as const satisfies Record<string, { label: string; li6Pct: number; channel: CoolantName; bulk: CoolantName; tritium: boolean }>;
export type Breeder = keyof typeof BREEDERS;

export interface BlanketDesign {
  geometry: Partial<BlanketParams>;
  /** Breeder concept (BREEDERS); default "flibe". */
  breeder?: Breeder;
  /** Pack key for the first-wall material ("W", "Be", "CFC", "Inconel"). */
  fwMaterial: string;
  /** Li-6 atom percent in the FLiBe (pack key). */
  li6Pct: number;
  fusionPowerMW: number;
  /** Plasma radiation + charge exchange on the first wall, MW/m^2. */
  qPlasma: number;
  channelVelocity: number;
  /** Bulk-tank volumetric flow, m^3/s (e.g. 18 inlets x 0.3 m^2 x 0.2 m/s = 1.08). */
  bulkFlow: number;
  inletK: number;
  /** FLiBe hydrogen solubility source (tritium.ts FLIBE_SOLUBILITY): spans ~3 decades. */
  solubility?: keyof typeof FLIBE_SOLUBILITY;
  /** Tank flow for the tritium transport (tritium.ts): "rans" (k-epsilon, recirculating; default)
   * or "potential" (the original, no recirculation; it has only the "distributed" layout). */
  tankFlow?: TankFlowModel;
  /** Tank inlet/outlet arrangement: "series" (the VV channel exhausts into the tank as a jet
   * carrying its tritium; default) or "distributed" (the original). */
  tankLayout?: TankLayout;
  /** Where the VV channel's bred tritium goes: "inflow" (it exhausts into the tank, as in Sorbom
   * 5.4.2 and the FESTIM study; default) or "outlet" (straight out, the original assumption). */
  tankChannelTritium?: "inflow" | "outlet";
  /** Equatorial ports (gpu.ts PortSpec): void through first wall .. tank wall, outboard. The
   * thermal and tritium models stay axisymmetric (they see the port-averaged maps). */
  ports?: PortSpec | null;
  /** Toroidal field at the vessel's R0 (T) for the 2-D thermal field's MHD diagnostics; default blanket-thermal's. */
  B0T?: number;
}

const MEV = 1.602176634e-13;
const T_MASS_MG = 3.01605 * 1.66053907e-21; // mg per tritium atom
const FPY_S = 3.15576e7;
/** Nb3Sn/REBCO fast-fluence lower bound used by Sorbom 2015 (n/cm^2, E > 0.1 MeV). */
export const TF_FLUENCE_LIMIT = 3e18;

export interface BlanketMetrics {
  histories: number;
  tbr: number;
  tbrErr: number;
  /** MW per layer at the design's fusion power (coupled n-gamma when `photons`, else local
   * KERMA x the pack's baseline photon_factor). heatingMW.coil is the cryogenic load. */
  heatingMW: Record<string, number>;
  /** Whether photons were transported, and the photon part of heatingMW per layer (MW). */
  photons: boolean;
  photonHeatingMW: Record<string, number>;
  nuclearMW: number;
  /** Nuclear heating over the 14.1 MeV neutron power. */
  energyMultiplication: number;
  thermal: ThermalResult;
  tritiumMgPerS: number;
  /** FLiBe volume (tank + channel), m^3, and its turnover time V/Q, s. */
  flibeM3: number;
  residenceS: number;
  /** Inventory between plug flow (P tau / 2) and a well-mixed tank (P tau), mg. */
  inventoryPlugMg: number;
  inventoryMixedMg: number;
  /** Peak (inboard face, midplane) fast (>0.1 MeV) TF fluence per full-power year, n/cm^2, and the years to TF_FLUENCE_LIMIT. */
  tfFluencePerFpy: number;
  tfLifetimeFpy: number;
  /** Relative standard error of the TF fluence (from per-dispatch batches; NaN with one batch). */
  tfRelErr: number;
  /** First-wall fast flux, n/cm^2/s. */
  fwFastFlux: number;
  map: Float64Array | null;
  /** Vessel dpa (NRT) and He per full-power year (damage.ts); null without a damage sidecar. */
  damage: VesselDamage | null;
  /** Activation, decay heat and contact dose after one full-power year (activation.ts
   * defaults); final result only, null without an activation sidecar. */
  activation?: ActivationResult | null;
  /** 2-D (R, Z) vessel temperature field (blanket-thermal evaluate2D) on this run's heating
   * map; null without a map. `thermal` stays as the 1-D Sorbom eqs. 30-33 comparison. */
  thermal2d: Field2DResult | null;
  /** Tank tritium transport (tritium.ts) on this run's production map; null without a map. */
  tritium: TritiumResult | null;
  /** Tank-wall permeation, fraction of bred tritium, for every solubility source (same field:
   * permeation is a few % at most, so it barely moves the concentrations). */
  permeationBySolubility: Record<string, number>;
  /** The map's (R, Z) grid, cm. */
  mapGrid?: MapGrid;
  /** Neutron source rate, n/s. */
  sourceRate: number;
  volumesM3: Record<string, number>;
}

export function regionVolumes(geom: BlanketGeometry, h = 1): Record<string, number> {
  const vol: Record<string, number> = {};
  const c = geom.coil;
  for (let R = 0; R < c.rmax; R += h) {
    for (let Z = c.zmin; Z < c.zmax; Z += h) {
      const r = geom.region(R + h / 2, Z + h / 2);
      if (r < 0) continue;
      const n = REGIONS[r]!;
      vol[n] = (vol[n] ?? 0) + 2 * Math.PI * (R + h / 2) * h * h * 1e-6;
    }
  }
  return vol;
}

function relErr(b: number[]): number {
  const n = b.length;
  if (n < 2) return NaN;
  const m = b.reduce((a, x) => a + x, 0) / n;
  return m > 0 ? Math.sqrt(b.reduce((a, x) => a + (x - m) ** 2, 0) / (n - 1) / n) / m : NaN;
}

export function metricsFrom(t: GpuTallies, d: BlanketDesign, geom: BlanketGeometry, vols: Record<string, number>): BlanketMetrics {
  const S = (d.fusionPowerMW * 1e6) / (17.59 * MEV); // neutrons/s
  const eVtoMW = (S * 1.602176634e-19) / 1e6;
  const heatingMW: Record<string, number> = {};
  REGIONS.forEach((r, i) => { if (t.heatingEV[i]! > 0) heatingMW[r] = t.heatingEV[i]! * eVtoMW; });
  const photonHeatingMW: Record<string, number> = {};
  if (t.photons) REGIONS.forEach((r, i) => { if (t.photonHeatingEV[i]! > 0) photonHeatingMW[r] = t.photonHeatingEV[i]! * eVtoMW; });
  const nuclearMW = Object.values(heatingMW).reduce((a, b) => a + b, 0);
  const bi = [REGIONS.indexOf("channel"), REGIONS.indexOf("blanket")];
  const tbr = t.tritium[bi[0]!]! + t.tritium[bi[1]!]!;
  const n = t.batchTBR.length;
  const bm = t.batchTBR.reduce((a, b) => a + b, 0) / n;
  const tbrErr = n > 1 ? Math.sqrt(t.batchTBR.reduce((a, b) => a + (b - bm) ** 2, 0) / (n - 1) / n) : NaN;
  const p = geom.p;
  const cool = coolantsOf(d);
  const thermal = vvThermal({
    heatingMW: {
      fw: heatingMW.fw ?? 0, vv_in: heatingMW.vv_in ?? 0, channel: heatingMW.channel ?? 0,
      be: heatingMW.be ?? 0, vv_out: heatingMW.vv_out ?? 0, blanket: heatingMW.blanket ?? 0,
    },
    qPlasma: d.qPlasma, wallArea: millerArea(p.R0 / 100, p.a / 100, p.kappa, p.delta), R0: p.R0 / 100,
    channelGap: p.channel_cm / 100, fwThick: p.fw_cm / 100, vvInThick: p.vv_in_cm / 100,
    channelVelocity: d.channelVelocity, tIn: d.inletK, bulkMassFlow: cool.bulk.rho * d.bulkFlow, flibe: cool.channel,
  });
  const tritiumMgPerS = tbr * S * T_MASS_MG;
  const flibeM3 = (vols.blanket ?? 0) + (vols.channel ?? 0);
  const residenceS = flibeM3 / d.bulkFlow;
  // the peak-fluence face of the inboard TF leg, cm^3 (gpu.ts TF_FACE_CM, TF_HALF_H_CM)
  const sr = geom.shield.rmin;
  const vInb = Math.PI * (sr ** 2 - (sr - TF_FACE_CM) ** 2) * 2 * TF_HALF_H_CM;
  const tfFlux = (t.fastTrackCoil * S) / vInb;
  const tfFluencePerFpy = tfFlux * FPY_S;
  return {
    histories: t.histories, tbr, tbrErr, heatingMW, nuclearMW, photons: t.photons, photonHeatingMW,
    energyMultiplication: nuclearMW / (d.fusionPowerMW * (14.06 / 17.59)),
    thermal, tritiumMgPerS, flibeM3, residenceS,
    inventoryPlugMg: (tritiumMgPerS * residenceS) / 2, inventoryMixedMg: tritiumMgPerS * residenceS,
    tfFluencePerFpy, tfRelErr: relErr(t.batchTF), tfLifetimeFpy: tfFluencePerFpy > 0 ? TF_FLUENCE_LIMIT / tfFluencePerFpy : Infinity,
    fwFastFlux: (t.fastTrackFw * S) / ((vols.fw ?? 1) * 1e6),
    map: t.map, sourceRate: S, volumesM3: vols, tritium: null, permeationBySolubility: {}, thermal2d: null, damage: null,
  };
}

/** Runs a design on the GPU. `onUpdate` sees metrics after every dispatch. */
export async function evaluateDesign(
  device: GPUDevice, pack: Neutpack, d: BlanketDesign, histories: number,
  onUpdate?: (m: BlanketMetrics) => boolean | void, seed = 1, damage: DamageSidecar | null = null,
  activation: ActivationSidecar | null = null,
): Promise<BlanketMetrics> {
  const geom = new BlanketGeometry(d.geometry);
  const vols = regionVolumes(geom, 2);
  const tr = new GpuTransport(device, pack, geom, undefined, undefined, undefined, undefined, damage, { ports: d.ports, activation });
  try {
    const m = (x: GpuTallies, withTritium: boolean): BlanketMetrics => {
      const base = { ...metricsFrom(x, d, geom, vols), mapGrid: tr.grid,
        damage: damage ? damageFromRates(x.dmgEV, x.heAtoms, damage, geom, (d.fusionPowerMW * 1e6) / (17.59 * 1.602176634e-13), DEFAULT_FILL) : null };
      if (withTritium && activation) base.activation = computeActivation(activation, x.actTrack, geom, base.sourceRate, { fill: DEFAULT_FILL });
      if (!withTritium || !x.map) return base;
      const br = BREEDERS[d.breeder ?? "flibe"];
      const T = (d.inletK + base.thermal.bulkOutlet) / 2;
      const tri = !br.tritium ? null : tritiumField(geom, tr.grid, x.map, base.sourceRate, {
        flow: d.bulkFlow, T, solubility: d.solubility ?? "calderoni2008", flowModel: d.tankFlow ?? "rans", layout: d.tankLayout, channelTritium: d.tankChannelTritium ?? "inflow",
      });
      const perm: Record<string, number> = {};
      const k0 = Math.sqrt(arrKH(d.solubility ?? "calderoni2008", T));
      if (tri) for (const sname of Object.keys(FLIBE_SOLUBILITY)) perm[sname] = (tri.permeationPerS / tri.bredPerS) * k0 / Math.sqrt(arrKH(sname, T));
      // vessel temperatures: our per-layer heating as fixed totals, its poloidal shape from the map
      const p = geom.p, shape = { R0: p.R0 / 100, a: p.a / 100, kappa: p.kappa, delta: p.delta };
      const layers = { fw: p.fw_cm / 100, vv_in: p.vv_in_cm / 100, channel: p.channel_cm / 100, be: p.be_cm / 100, vv_out: p.vv_out_cm / 100 };
      const h = base.heatingMW;
      const MW = { fw: h.fw ?? 0, vv_in: h.vv_in ?? 0, channel: h.channel ?? 0, be: h.be ?? 0, vv_out: h.vv_out ?? 0, blanket: h.blanket ?? 0 };
      let thermal2d: Field2DResult | null = null;
      // absent (0 cm) layers drop out of the mesh (blanket-thermal d76f065); a 0 cm
      // channel is an error there, and the page keeps the channel >= 0.5 cm
      try {
        thermal2d = evaluate2D(withDesign({
          shape, layers, fusionPowerMW: d.fusionPowerMW, surfaceHeat: { kind: "fixed", MWm2: d.qPlasma },
          heating: { MW, fusionPowerMW: d.fusionPowerMW, shape, layers, mode: "total" },
          channel: { massFlowKgS: massFlowForVelocity(d.channelVelocity, shape.R0, layers.channel, COOLANTS[br.channel].rho(d.inletK)), inletK: d.inletK },
          bulk: { massFlowKgS: COOLANTS[br.bulk].rho(d.inletK) * d.bulkFlow, inletK: d.inletK },
          fluid: br.channel,
          ...(d.B0T !== undefined ? { B0T: d.B0T } : {}),
        }), { map: { data: x.map, stride: 2, grid: tr.grid } });
      } catch (e) { console.warn("evaluate2D", e); }
      return { ...base, tritium: tri, permeationBySolubility: perm, thermal2d };
    };
    const t = await tr.run(histories, seed, onUpdate ? (x) => onUpdate(m(x, false)) : undefined);
    return m(t, true);
  } finally {
    tr.destroy();
  }
}

/** The fast tier's constant coolant properties for a design (FLiBe keeps Sorbom's set). */
function coolantsOf(d: BlanketDesign): { channel: FlibeProps; bulk: FlibeProps } {
  const b = d.breeder ?? "flibe";
  if (b === "flibe") return { channel: FLIBE, bulk: FLIBE };
  const B = BREEDERS[b];
  return { channel: propsAt(COOLANTS[B.channel], d.inletK), bulk: propsAt(COOLANTS[B.bulk], d.inletK) };
}

function arrKH(name: string, T: number): number {
  const a = FLIBE_SOLUBILITY[name as keyof typeof FLIBE_SOLUBILITY]!;
  return a.pre * Math.exp(-a.E / (8.617333e-5 * T));
}
