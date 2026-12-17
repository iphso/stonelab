// Cutters and work materials for the milling oracle. Units: mm, N, MPa (= N/mm^2), m/min, minutes.
//
// Every number says where it came from. MEM = recalled from a textbook, not re-read; EST = an order-of-
// magnitude engineering value chosen here; FIT = fitted to a named data set. None is a measured value for a
// specific machine, so absolute forces and lives are estimates; the oracle's claim is ranking.

export interface Endmill {
  /** flat: square end; ball: cornerRadius = D/2; bull: 0 < cornerRadius < D/2. */
  kind: "flat" | "ball" | "bull";
  /** Cutting diameter, mm. */
  diameter: number;
  /** Corner radius, mm (0 flat, D/2 ball). */
  cornerRadius: number;
  flutes: number;
  /** Helix angle, degrees (right-hand cut, right-hand helix). */
  helix: number;
  /** Length of cutting edge, mm. */
  fluteLength: number;
  /** Gauge length from holder face to tip, mm. */
  stickout: number;
  /** Young's modulus, MPa (cemented carbide ~ 600 GPa). */
  E: number;
  /** Effective bending diameter of the fluted section as a fraction of D (fluted cores ~0.75-0.85). */
  coreRatio: number;
  /** Bending strength used for the breakage margin, MPa. Carbide TRS is ~3-4 GPa; fatigue is lower. */
  strength: number;
  /** Cutting-edge (hone) radius, mm: chips thinner than this plough rather than cut. */
  edgeRadius: number;
}

export function carbideEndmill(diameter: number, flutes = 3, o: Partial<Endmill> = {}): Endmill {
  return {
    kind: "flat", diameter, cornerRadius: 0, flutes, helix: 35, fluteLength: 2 * diameter, stickout: 3.5 * diameter,
    E: 600e3, coreRatio: 0.8, strength: 2000 /* EST: fatigue-limited, below TRS */, edgeRadius: 0.01, ...o,
  };
}

/** Ball end mill: corner radius D/2. Helix lag on the ball as for a constant-lead helix (Lee & Altintas 1996). */
export function ballEndmill(diameter: number, flutes = 2, o: Partial<Endmill> = {}): Endmill {
  return carbideEndmill(diameter, flutes, { ...o, kind: "ball", cornerRadius: diameter / 2 });
}

/** Bull-nose (toroidal) end mill with corner radius rc. */
export function bullEndmill(diameter: number, rc: number, flutes = 3, o: Partial<Endmill> = {}): Endmill {
  if (!(rc > 0 && rc < diameter / 2)) throw new Error(`bull-nose corner radius ${rc} not in (0, ${diameter / 2})`);
  return carbideEndmill(diameter, flutes, { ...o, kind: "bull", cornerRadius: rc });
}

/** Height of the cutter's surface above its tip at radius r (Infinity outside the cutter). */
export function profileHeight(t: Pick<Endmill, "diameter" | "cornerRadius">, r: number): number {
  const R = t.diameter / 2, rc = t.cornerRadius;
  if (r > R) return Infinity;
  const d = r - (R - rc);
  return d <= 0 ? 0 : rc - Math.sqrt(Math.max(0, rc * rc - d * d));
}

export interface WorkMaterial {
  name: string;
  /** Linear edge-force model (Altintas): dF = Kc h db + Ke db. Kc in MPa, Ke in N/mm. */
  Ktc: number; Krc: number; Kac: number;
  Kte: number; Kre: number; Kae: number;
  /** Tool life to flank wear VB = 0.3 mm, minutes in cut: T = Tref (V / Vref)^(-1/n) (Fe / Fref)^(-m), V in m/min,
   *  Fe the mean tangential force per edge over a revolution (N). Taylor in speed; in load instead of chip
   *  thickness, so depth, feed and immersion all count (see lifeMinutes). */
  life: { Tref: number; Vref: number; Fref: number; n: number; m: number };
  /** Wear feeding back into force (flank rubbing on the engaged edge): rise of the edge coefficients Kte, Kre (N/mm)
   *  at life fraction D = 1 (VB 0.3 mm), linear in D. Absent: forces do not depend on wear. */
  wearEdge?: { Kte: number; Kre: number };
  source: string;
}

/** FIT: NASA Ames milling wear set (70 mm face mill, 6 coated-carbide inserts, 200 m/min, ap 0.75/1.5 mm,
 *  0.25/0.5 mm/rev), life to VB = 0.3 mm against the model's mean edge load; scripts/nasa-wear.test.ts. */
// m fixed at 1 (free fit 0.92): life inversely proportional to load, i.e. a fixed wear energy per edge. Held out by
// condition: 22 % rms in life, against 14 % between replicate runs and 61 % for the previous chip-thickness law.
export const NASA_LIFE = { m: 1, iron: { Tref: 13.0, Fref: 100 }, steel: { Tref: 4.7, Fref: 100 } };

/** Wear feeding back into force (WorkMaterial.wearEdge). Kte rise: FIT to the NASA spindle current against t / life
 *  (mean over cases; nasa.ts). Kre / Kte = 0.5: FIT to the direction of the static force rise on the PHM 2010 ball
 *  cutter (phm.ts; 1 degree of freedom, 12 % residual), transferred to these materials. PHM's own rise, 107-116 N/mm
 *  in Kte for stainless HRC52, is not a material here (its cutting coefficients are unknown). */
export const WEAR_EDGE = { iron: { Kte: 81.5, Kre: 41 }, steel: { Kte: 53.4, Kre: 27 }, KreOverKte: 0.5 };

export const AL7050: WorkMaterial = {
  name: "Al7050-T7451",
  Ktc: 796, Krc: 168.8, Kac: 222, Kte: 27.7, Kre: 30.8, Kae: 1.8,
  // EST: carbide in aluminium lives long; wear here is mostly edge build-up, which this law does not model.
  // No wearEdge: no data for wear forces in aluminium.
  life: { Tref: 700, Vref: 300, Fref: 50, n: 0.35, m: 1 },
  source: "K: Altintas, Manufacturing Automation (2nd ed.), carbide flat end mill, MEM. Life: EST (m from NASA mill).",
};

export const AL6061: WorkMaterial = {
  name: "Al6061-T6",
  // FIT: mean forces of NIST/ORNL mds2-3121 passes 1-6 only (2500 rpm, ae 3.175 mm, fz 0.025-0.152 mm,
  // 12.7 mm 3-flute carbide, helix fitted 40 deg from the tooth-period shape). Held out: ae 6.35 mm mean xy
  // force 12 % rms, 5000 rpm 9 %. Kae fitted -0.7, set to 0. See docs/milling.md.
  Ktc: 900, Krc: 375, Kac: 199, Kte: 16.5, Kre: 13.5, Kae: 0,
  life: { Tref: 700, Vref: 300, Fref: 50, n: 0.35, m: 1 }, // EST, as Al7050
  source: "K: FIT to NIST mds2-3121 (one tool, one machine). Life: EST.",
};

export const STEEL1045: WorkMaterial = {
  name: "AISI 1045",
  Ktc: 2100, Krc: 800, Kac: 400, Kte: 35, Kre: 45, Kae: 5,
  // EST: coated carbide in medium-carbon steel, n = 0.25 (Taylor, speed); Tref, Fref, m as NASA_STEEL.
  life: { Tref: NASA_LIFE.steel.Tref, Vref: 200, Fref: NASA_LIFE.steel.Fref, n: 0.25, m: NASA_LIFE.m },
  wearEdge: WEAR_EDGE.steel, // EST: as the NASA steel
  source: "K: EST from published magnitudes for medium-carbon steel. Life: n EST, load term from the NASA steel fit. Wear force: as NASA steel.",
};

// Cast iron and the steel of the NASA set. Ktc of the steel: EST (as 1045). The rest: FIT to the fresh-tool
// spindle current of the same set (ratios only, current is uncalibrated): Ktc iron / Ktc steel and Kte/Ktc per
// material, full-immersion flat-cutter geometry assumed (insert lead angle not documented). Radial and axial
// coefficients: EST, in the 1045 ratios.
export const NASA_IRON: WorkMaterial = {
  name: "cast iron (NASA mill set)",
  Ktc: 650, Krc: 250, Kac: 125, Kte: 46, Kre: 60, Kae: 5,
  life: { Tref: NASA_LIFE.iron.Tref, Vref: 200, Fref: NASA_LIFE.iron.Fref, n: 0.25, m: NASA_LIFE.m },
  wearEdge: WEAR_EDGE.iron,
  source: "K: Ktc/Kte FIT to NASA spindle current, scaled to steel Ktc EST. Life: FIT NASA (n EST). Wear force: FIT NASA current (Kte), PHM (Kre/Kte).",
};
export const NASA_STEEL: WorkMaterial = {
  name: "steel J45 (NASA mill set)",
  Ktc: 2100, Krc: 800, Kac: 400, Kte: 30, Kre: 40, Kae: 5,
  life: { Tref: NASA_LIFE.steel.Tref, Vref: 200, Fref: NASA_LIFE.steel.Fref, n: 0.25, m: NASA_LIFE.m },
  wearEdge: WEAR_EDGE.steel,
  source: "K: Ktc EST, Kte/Ktc FIT to NASA spindle current. Life: FIT NASA (n EST). Wear force: FIT NASA current (Kte), PHM (Kre/Kte).",
};

/** Tool life (minutes in cut, to VB = 0.3 mm) at cutting speed V (m/min) and mean tangential force per edge Fe (N). */
export function lifeMinutes(m: WorkMaterial, V: number, Fe: number): number {
  const { Tref, Vref, Fref, n, m: k } = m.life;
  return Tref * Math.pow(V / Vref, -1 / n) * Math.pow(Math.max(Fe, 1e-6) / Fref, -k);
}

/** Flank wear (mm) after a fraction D of the life above. FIT: pooled median of the 15 NASA cases (both materials)
 *  against time over each case's own life; three stages (break-in, steady, accelerating). */
export const FLANK_WEAR = { D: [0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2], VB: [0, 0.08, 0.13, 0.19, 0.26, 0.3, 0.4, 0.5, 0.75] };
export function flankWear(D: number): number {
  const { D: x, VB: y } = FLANK_WEAR;
  if (D <= 0) return 0;
  for (let i = 1; i < x.length; i++) if (D <= x[i]!) return y[i - 1]! + ((D - x[i - 1]!) * (y[i]! - y[i - 1]!)) / (x[i]! - x[i - 1]!);
  const n = x.length - 1;
  return y[n]! + ((D - x[n]!) * (y[n]! - y[n - 1]!)) / (x[n]! - x[n - 1]!);
}
