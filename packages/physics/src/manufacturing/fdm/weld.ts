// Weld strength from thermal history: non-isothermal reptation healing at a bead-to-bead interface.
//
//   D = min(1, (J / t_r,ref)^(1/4)),   J = integral over T > Tg of dt / a(T),   log10 a(T) = WLF(T) - WLF(T_ref),
//   WLF(T) = -C1 (T - Tg) / (C2 + T - Tg)        (Yang & Pitchumani 2002 form; Wool's t^(1/4) strength law)
//
// A weld's strength over the bulk's is D times its contact. The interface's history comes from a landing model: a road
// of height h, all at the melt temperature, lands on a substrate at the temperature the part had there at that moment
// (from the part-scale thermal solve, which is far too coarse in time to resolve the first second, where welding
// happens). 1D through the contact: the road above, the substrate below (semi-infinite: held at its temperature 3 mm
// down), convection plus radiation from the road's top; `side` adds the loss of a single-road wall's two faces.
// Converged: halving the cell and the first step moves J by < 0.5 % (test/manufacturing/weld.test.ts).
//
// t_r,ref is an EFFECTIVE constant, calibrated through this landing model on Coogan & Kazmer's HIPS interlayer
// strengths (validation/fdm/coogan_heal*). It absorbs whatever the model gets wrong about the interface temperature
// (nozzle contact, the WLF form far above Tg), so it is not the polymer's reptation time and does not transfer to
// another thermal model. Other polymers: by corresponding states (same t_r at the same T - Tg), an assumption.

export interface HealingMaterial {
  name: string;
  /** degC; WLF constants at Tg (C2 in K). */
  Tg: number; C1: number; C2: number;
  /** Effective reptation time at Tref, s. */
  tRef: number; Tref: number;
  /** Thermal: W/m/K, kg/m^3, J/kg/K; emissivity. */
  k: number; rho: number; cp: number; emissivity: number;
}

import type { Deposit } from "./deposit.js";
import type { ThermalState } from "./thermal.js";

const SIGMA = 5.670374419e-8;
export const wlf = (m: HealingMaterial, T: number) => (-m.C1 * (T - m.Tg)) / (m.C2 + T - m.Tg);
/** 1 / a(T): healing speed relative to Tref; zero at and below Tg. */
export const healRate = (m: HealingMaterial, T: number) => (T > m.Tg ? 10 ** (wlf(m, m.Tref) - wlf(m, T)) : 0);
export const healed = (m: HealingMaterial, J: number) => Math.min(1, (Math.max(0, J) / m.tRef) ** 0.25);

export interface Landing {
  /** Melt and substrate temperature at landing, air, degC. */
  Tm: number; Tsub: number; Tinf: number;
  /** Road height, m. Convection W/m^2/K. */
  h: number; hconv: number;
  /** Side loss of a single-road wall of this width, m (0: none, the road has neighbours). */
  side?: number;
  /** Depth at which the substrate is held at Tsub, m (default 3 mm of part; a road on the bed: its height). */
  depth?: number;
  /** Cells per road height (default 32) and first step, s (default 1e-4): for convergence checks. */
  cells?: number; dt0?: number;
  /** Stop once J reaches this (s at Tref): past t_r,ref the weld is fully healed and more J changes nothing. */
  Jmax?: number;
}

/** J (s at Tref) at the interface of a road landing on its substrate, and the time it spent above Tg. */
export function landing(m: HealingMaterial, o: Landing): { J: number; above: number; peak: number } {
  const N = o.cells ?? 32, dz = o.h / N, Ns = Math.max(1, Math.ceil((o.depth ?? 3e-3) / dz)), n = N + Ns; // cells 0..Ns-1 substrate (bottom first)
  const T = new Float64Array(n);
  for (let i = 0; i < n; i++) T[i] = i < Ns ? o.Tsub : o.Tm;
  const C = m.rho * m.cp * dz, g = m.k / dz, a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), r = new Float64Array(n);
  const K0 = o.Tinf + 273.15;
  let t = 0, dt = o.dt0 ?? 1e-4, J = 0, above = 0, peak = -Infinity;
  for (let s = 0; s < 200000 && t < 120; s++) {
    const Ts = T[n - 1]! + 273.15, hr = m.emissivity * SIGMA * (Ts * Ts + K0 * K0) * (Ts + K0), ht = o.hconv + hr;
    const sideG = o.side ? (2 * (o.hconv + hr) * dz) / o.side : 0; // W/m^2/K per cell of a w-wide wall, per unit width
    for (let i = 0; i < n; i++) {
      a[i] = i > 0 ? -g : 0; c[i] = i < n - 1 ? -g : 0;
      b[i] = C / dt + (i > 0 ? g : 0) + (i < n - 1 ? g : 0) + (i >= Ns ? sideG : 0);
      r[i] = (C / dt) * T[i]! + (i >= Ns ? sideG * o.Tinf : 0);
    }
    b[0] += 2 * g; r[0] += 2 * g * o.Tsub; // held at `depth`
    const top = 1 / (dz / (2 * m.k) + 1 / ht); b[n - 1] += top; r[n - 1] += top * o.Tinf;
    for (let i = 1; i < n; i++) { const w = a[i]! / b[i - 1]!; b[i] -= w * c[i - 1]!; r[i] -= w * r[i - 1]!; }
    T[n - 1] = r[n - 1]! / b[n - 1]!;
    for (let i = n - 2; i >= 0; i--) T[i] = (r[i]! - c[i]! * T[i + 1]!) / b[i]!;
    t += dt;
    const Ti = 0.5 * (T[Ns - 1]! + T[Ns]!);
    peak = Math.max(peak, Ti);
    const q = healRate(m, Ti);
    if (q > 0) { J += q * dt; above += dt; if (o.Jmax !== undefined && J >= o.Jmax) break; } else if (t > 1e-2) break;
    dt = Math.min(dt * 1.05, 0.05);
  }
  return { J, above, peak };
}

/** J over a range of substrate temperatures for one print setting (the part-scale solve then reads it off). */
export function landingTable(m: HealingMaterial, o: Omit<Landing, "Tsub">, T0: number, T1: number, step = 2): (Tsub: number) => number {
  const N = Math.max(1, Math.ceil((T1 - T0) / step)), J = new Float64Array(N + 1);
  for (let i = 0; i <= N; i++) J[i] = landing(m, { ...o, Tsub: T0 + ((T1 - T0) * i) / N }).J;
  return (Ts) => {
    const x = Math.min(N, Math.max(0, ((Ts - T0) / (T1 - T0)) * N)), i = Math.min(N - 1, Math.floor(x)), f = x - i;
    return Math.exp((1 - f) * Math.log(J[i]! + 1e-300) + f * Math.log(J[i + 1]! + 1e-300));
  };
}

/** HIPS: polystyrene WLF (Ferry) at Tg 100 C; thermal constants round literature values; tRef from Coogan & Kazmer
 *  (validation/fdm/coogan_heal_calibrated.json), effective, see above. */
export const HIPS_HEAL: HealingMaterial = { name: "HIPS", Tg: 100, C1: 13.7, C2: 50, tRef: 5.73e-4, Tref: 200, k: 0.16, rho: 1040, cp: 1800, emissivity: 0.9 };
/** PLA by corresponding states from HIPS (same WLF, same t_r at Tg + 100): NOT calibrated on PLA. Tg 60 C;
 *  k 0.2 W/m/K, rho 1240, cp 1800 as in the rest of fdm/. */
export const PLA_HEAL: HealingMaterial = { ...HIPS_HEAL, name: "PLA (from HIPS, uncalibrated)", Tg: 60, Tref: 160, k: 0.2, rho: 1240 };

/** Healing per deposit voxel, from the part-scale thermal solve's landing temperatures: `layer` on the voxel's lower
 *  z face, `bead` the weaker of its x and y faces with another bead; 1 where the voxel has no such face (its weld,
 *  if any, is elsewhere and the element averages over it). Road height and air from the print; melt per voxel. */
export function healField(d: Deposit, s: Pick<ThermalState, "landing">, m: HealingMaterial, o: { h: number; Tinf: number; hconv: number; step?: number }): { layer: Float32Array; bead: Float32Array; landings: number } {
  const n = d.phi.length, layer = new Float32Array(n).fill(1), bead = new Float32Array(n).fill(1), tables = new Map<number, (T: number) => number>();
  const J = (Tm: number, Ts: number) => {
    const key = Math.round(Tm);
    let f = tables.get(key);
    // Jmax: entries past full healing stop there (16 t_r: D would be 2, so interpolating towards one stays healed).
    if (!f) { f = landingTable(m, { Tm: key, Tinf: o.Tinf, h: o.h, hconv: o.hconv, Jmax: 16 * m.tRef }, o.Tinf, key, o.step ?? 2); tables.set(key, f); }
    return f(Math.min(key, Math.max(o.Tinf, Ts)));
  };
  let landings = 0;
  for (let c = 0; c < n; c++) {
    if (!(d.phi[c]! > 0)) continue;
    const Tm = d.T[c]!, z = s.landing[2][c]!;
    if (!Number.isNaN(z)) { layer[c] = healed(m, J(Tm, z)); landings++; }
    for (const a of [0, 1] as const) { const t = s.landing[a][c]!; if (!Number.isNaN(t)) { bead[c] = Math.min(bead[c]!, healed(m, J(Tm, t))); landings++; } }
  }
  return { layer, bead, landings };
}
