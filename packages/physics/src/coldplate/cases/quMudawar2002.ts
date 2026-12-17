// Qu & Mudawar (2002), IJHMT 45:2549-2565: copper heat sink, 21 channels 231 x 713 um, L 44.764 mm,
// water at 15 C, effective heat flux 100 or 200 W/cm^2 on the 1.0 x 4.48 cm planform. The paper's
// own numerical model is a single unit cell (its Fig. 3, Table 1), and so is this one:
//   y: half wall 118 um | channel 231 um | half wall 118 um   (symmetry planes at both sides)
//   z: copper 5.637 mm | channel 0.713 mm | polycarbonate cover 12.7 mm (k 0.2)
//   bottom (wall A): q_bot = P / (N A_bot), A_bot the copper part of the unit-cell bottom;
//   top (wall C): natural convection h = 10 W/m^2K to 25 C; other solid faces adiabatic;
//   inlet: uniform velocity at T_in; outlet: fully developed (here: fixed pressure, zero gradient).
// Three 1.6 mm air-filled slots cut up from the bottom between the thermocouple stations (paper
// Sec. 2.2; dips in its Fig. 7). Their depth into the unit cell is NOT given in the paper: it is a
// parameter here (`slotTop`, mm above the unit-cell bottom) and part of the input uncertainty.
// Thermocouples: x = 5, 16.588, 28.176, 39.764 mm, z = 3.175 mm (6.35 - 3.175 below the top surface).

import type { ChtProblem, Coolant } from "../cht.js";
import { waterConductivity, waterViscosity } from "../cht.js";
import { Grid3, axisFaces, paintBox, type Segment } from "../grid.js";

export const QM = {
  Ww: 118e-6, Wch: 231e-6, Hw1: 12.7e-3, Hch: 713e-6, Hw2: 5.637e-3, L: 44.764e-3, N: 21, At: 1.0e-2 * 4.48e-2,
  tcX: [5e-3, 16.588e-3, 28.176e-3, 39.764e-3], tcZ: 3.175e-3, slotW: 1.6e-3,
  Tin: 288.15, kCu: 401, kPc: 0.2, kAir: 0.026, kG7: 0.29, hTop: 10, Tamb: 298.15,
} as const;

/** Water as the paper models it: constant properties except viscosity. */
export const water15: Coolant = { name: "water", rho: 999.1, cp: 4182, k: 0.6, mu: waterViscosity };
/** Water with temperature-dependent conductivity as well. */
export const water15k: Coolant = { ...water15, k: waterConductivity };

export const dh = (2 * QM.Wch * QM.Hch) / (QM.Wch + QM.Hch);

export interface QmOptions {
  Re: number;
  /** Effective heat flux on the planform, W/cm^2. */
  qEff: number;
  /** Top of the air slots above the unit-cell bottom, m (0: no slots). */
  slotTop?: number;
  /** Grid scale: 1 is ~100 x 20 x 40. */
  scale?: number;
  coolant?: Coolant;
  /** Model the shallow plenums: fluid slabs of the channel's depth spanning the full unit-cell width
   *  (y 0..W), `up` m upstream and `down` m downstream of the channels, over a G-7 housing (k 0.29) and
   *  under the cover. The inlet is then a uniform velocity uIn Wch / W at x = -up; the fins have blunt
   *  leading and trailing edges, so the abrupt contraction and expansion are resolved. */
  plenum?: { up: number; down: number };
  /** Departures from the nominal device, for sensitivity studies: channel width and depth (m; the
   *  pitch and the copper top surface stay fixed, so a wider channel thins the fin and a deeper one
   *  is cut further into the base) and a flow-rate factor. The volumetric flow is the one implied by
   *  Re with the nominal dimensions (the measured quantity), times `flowScale`. */
  geom?: { Wch?: number; Hch?: number; flowScale?: number };
}

export function quMudawarCase(o: QmOptions): ChtProblem & { uIn: number; qBot: number; power: number } {
  const s = o.scale ?? 1;
  const cool = o.coolant ?? water15k;
  const muIn = typeof cool.mu === "number" ? cool.mu : cool.mu(QM.Tin);
  const Wch = o.geom?.Wch ?? QM.Wch, Hch = o.geom?.Hch ?? QM.Hch;
  const Ww = QM.Ww + (QM.Wch - Wch) / 2, Hw2 = QM.Hw2 + QM.Hch - Hch;
  const uIn = (((o.Re * muIn) / (cool.rho * dh)) * QM.Wch * QM.Hch * (o.geom?.flowScale ?? 1)) / (Wch * Hch);
  const slotTop = o.slotTop ?? 0;
  // Slots centred between thermocouples.
  const slots = [0, 1, 2].map((i) => 0.5 * (QM.tcX[i]! + QM.tcX[i + 1]!));
  const up = o.plenum?.up ?? 0, down = o.plenum?.down ?? 0;
  const xs: Segment[] = [];
  if (up > 0) xs.push({ length: up, n: Math.max(2, Math.round(10 * s)), cluster: "end", beta: 2.5 });
  let x = 0;
  const nx = (len: number) => Math.max(2, Math.round((len / QM.L) * 80 * s));
  slots.forEach((c, i) => {
    const a = c - QM.slotW / 2;
    xs.push(i === 0 ? { length: a - x, n: nx(a - x) + Math.round(10 * s), cluster: "start", beta: 2 } : { length: a - x, n: nx(a - x) });
    xs.push({ length: QM.slotW, n: Math.max(2, Math.round(4 * s)) });
    x = a + QM.slotW;
  });
  xs.push(down > 0 ? { length: QM.L - x, n: nx(QM.L - x) + Math.round(4 * s), cluster: "end", beta: 1.5 } : { length: QM.L - x, n: nx(QM.L - x) });
  if (down > 0) xs.push({ length: down, n: Math.max(2, Math.round(6 * s)), cluster: "start", beta: 2.5 });
  const ys: Segment[] = [
    { length: Ww, n: Math.round(4 * s) },
    { length: Wch, n: Math.round(12 * s), cluster: "both", beta: 1.5 },
    { length: Ww, n: Math.round(4 * s) },
  ];
  const zs: Segment[] = [];
  if (slotTop > 0) zs.push({ length: slotTop, n: Math.round(4 * s) }, { length: Hw2 - slotTop, n: Math.round(6 * s) });
  else zs.push({ length: Hw2, n: Math.round(10 * s) });
  zs.push({ length: Hch, n: Math.round(20 * s), cluster: "both", beta: 1.5 }, { length: QM.Hw1, n: Math.round(8 * s), cluster: "start", beta: 2.5 });
  const grid = new Grid3(axisFaces(xs, -up), axisFaces(ys), axisFaces(zs));
  // Materials: 0 copper, 1 water, 2 polycarbonate, 3 air, 4 G-7 housing (plenum floor).
  const mat = new Uint8Array(grid.n);
  const W = 2 * Ww + Wch, zc0 = Hw2, zc1 = Hw2 + Hch, H = zc1 + QM.Hw1;
  paintBox(grid, mat, [0, QM.L, Ww, Ww + Wch, zc0, zc1], 1);
  paintBox(grid, mat, [-up, QM.L + down, 0, W, zc1, H], 2);
  if (up > 0) { paintBox(grid, mat, [-up, 0, 0, W, zc0, zc1], 1); paintBox(grid, mat, [-up, 0, 0, W, 0, zc0], 4); }
  if (down > 0) { paintBox(grid, mat, [QM.L, QM.L + down, 0, W, zc0, zc1], 1); paintBox(grid, mat, [QM.L, QM.L + down, 0, W, 0, zc0], 4); }
  if (slotTop > 0) for (const c of slots) paintBox(grid, mat, [c - QM.slotW / 2, c + QM.slotW / 2, 0, W, 0, slotTop], 3);
  const power = o.qEff * 1e4 * QM.At;
  const aBot = W * (QM.L - (slotTop > 0 ? 3 * QM.slotW : 0));
  const qBot = power / (QM.N * aBot);
  // Bottom flux on copper only: the slots' bottom faces are adiabatic (patches later override earlier).
  const bottom = [{ name: "heater", side: "z-" as const, kind: "flux" as const, q: qBot, ...(up > 0 || down > 0 ? { rect: [0, QM.L, 0, W] as const } : {}) }];
  const slotBottoms = slotTop > 0 ? slots.map((c, i) => ({ name: `slot${i}`, side: "z-" as const, kind: "flux" as const, q: 0, rect: [c - QM.slotW / 2, c + QM.slotW / 2, 0, W] as const })) : [];
  return {
    grid, mat, fluidMaterial: 1, coolant: cool,
    materials: [{ name: "copper", k: QM.kCu }, { name: "water", k: typeof cool.k === "number" ? cool.k : cool.k(QM.Tin) }, { name: "polycarbonate", k: QM.kPc }, { name: "air", k: QM.kAir }, { name: "G-7 housing", k: QM.kG7 }],
    flowBoundaries: [
      { name: "inlet", side: "x-", kind: "inlet", velocity: up > 0 ? (uIn * Wch) / W : uIn },
      { name: "outlet", side: "x+", kind: "outlet", p: 0 },
    ],
    thermalBoundaries: [...bottom, ...slotBottoms, { name: "top", side: "z+", kind: "convection", h: QM.hTop, Tinf: QM.Tamb }],
    Tin: QM.Tin, uIn, qBot, power: power / QM.N,
  };
}
