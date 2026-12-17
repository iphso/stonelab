/** AMJUEL (EIRENE, D. Reiter, FZ Juelich) H.4 double-polynomial rate fits and a reduced
 * hydrogen-molecule model built from them.
 *
 *   ln <sv>[cm^3/s] = sum_{i,j} a[i][j] (ln T[eV])^i (ln(n_e[cm^-3] / 1e8))^j
 *
 * Coefficients: test/plasma/fixtures/amjuel_h2.json, extracted verbatim from amjuel.tex by
 * scripts/exhaust/data/amjuel_h4_extract.py. Fits are valid for n_e = 1e14..1e22 m^-3; inputs are
 * clamped to that range and to T = 0.3..1000 eV: outside it some fits diverge (3.2.3i reaches
 * 1e+18 m^3/s at 0.1 eV and several jump by orders above 1 keV). Below 0.3 eV the molecular rates
 * are negligible anyway; above 1 keV no molecule survives.
 *
 * The molecule model (cold D2 at E = 0.1 eV, H2+ and H- in quasi-steady state, vibrational
 * populations in equilibrium with T_e = T_i, n_e = n_i, all as AMJUEL assumes) destroys a molecule by:
 *   2.2.5g  e + H2 -> e + H + H                    (dissociation)
 *   2.2.9   e + H2 -> 2e + H2+, then H2+ by 2.2.14 (-> H + H), 2.2.12 (-> e + H + H+) or 2.2.11
 *           (-> 2e + 2H+) in proportion to their rates
 *   2.2.10  e + H2 -> 2e + H + H+                  (dissociative ionisation)
 *   3.2.3r + 2.2.17r  MAR: p + H2 (+e) -> 3H       (via H2+ and via H-)
 *   3.2.3d + 2.2.17d  MAD: p + H2 (+e) -> p + 2H
 *   3.2.3i            MAI: p + H2 (+e) -> 2p + H + e
 * Every channel conserves hydrogen nuclei: atoms + net ions = 2 per molecule.
 *
 * Electron energy costs per event (eV) are not in AMJUEL's H.10 set for these reactions; the defaults
 * are threshold-scale values (Janev & Reiter 2002 / SOLPS practice) and uncertain to ~ +-50%: they
 * are options. Hydrogen rates are used for deuterium unscaled (isotope effects on MAR are known to
 * be significant -- a stated limitation). Vibrational excitation losses are not counted separately. */

export interface AmjuelFile { reactions: Record<string, { label: string; coeffs_T_by_E: number[][] }> }

export class AmjuelH4 {
  constructor(readonly a: number[][], readonly Tmin = 0.3, readonly Tmax = 1000) {}
  /** <sigma v> in m^3/s at T (eV), n_e (m^-3). */
  at(T: number, ne: number): number {
    const lT = Math.log(Math.min(Math.max(T, this.Tmin), this.Tmax));
    const lN = Math.log(Math.min(Math.max(ne, 1e14), 1e22) * 1e-14);
    const a = this.a;
    let s = 0, pT = 1;
    for (let i = 0; i < 9; i++) {
      let r = 0, pN = 1;
      for (let j = 0; j < 9; j++) { r += a[i][j] * pN; pN *= lN; }
      s += r * pT; pT *= lT;
    }
    return Math.exp(s) * 1e-6;
  }
}

export interface MoleculeEnergyCosts {
  dissociation: number; ionisation: number; dissociativeIonisation: number;
  /** H2+ -> H + H+ by electron impact (2.2.12) and MAD. */
  dissociativeExcitation: number;
  /** H2+ -> 2H+ (2.2.11) and MAI. */
  ionIonisation: number;
}

/** Per-molecule coefficients at (T, n_e): multiply by n_e (m^-3) for a rate per molecule (1/s). */
export interface MoleculeCoefficients {
  /** Total destruction <sv> (m^3/s). */
  destroy: number;
  /** Net plasma ions created per destruction, as a <sv>-weighted sum (m^3/s): can be negative (MAR). */
  ions: number;
  /** Atoms created (m^3/s-weighted). ions + atoms = 2 destroy. */
  atoms: number;
  /** MAR events (each removes one ion-electron pair). */
  mar: number;
  /** Electron energy spent (J m^3/s), excluding the thermal energy of the pairs MAR removes. */
  eLoss: number;
  /** Channel breakdown (m^3/s). */
  ch: { diss: number; ion: number; dissIon: number; mar: number; mad: number; mai: number };
}

export class MolecularRates {
  private readonly r: Record<string, AmjuelH4> = {};
  readonly cost: MoleculeEnergyCosts;
  constructor(file: AmjuelFile, cost: Partial<MoleculeEnergyCosts> = {}) {
    for (const [k, v] of Object.entries(file.reactions)) this.r[k] = new AmjuelH4(v.coeffs_T_by_E);
    for (const k of ["2.2.5g", "2.2.9", "2.2.10", "2.2.11", "2.2.12", "2.2.14", "3.2.3r", "3.2.3d", "3.2.3i", "2.2.17r", "2.2.17d"])
      if (!this.r[k]) throw new Error(`AMJUEL fixture lacks reaction ${k}`);
    this.cost = { dissociation: 10.5, ionisation: 15.4, dissociativeIonisation: 18, dissociativeExcitation: 10.5, ionIonisation: 15.5, ...cost };
  }

  at(T: number, ne: number): MoleculeCoefficients {
    const r = this.r, c = this.cost, e = 1.602176634e-19;
    const diss = r["2.2.5g"].at(T, ne), ion = r["2.2.9"].at(T, ne), dissIon = r["2.2.10"].at(T, ne);
    const mar = r["3.2.3r"].at(T, ne) + r["2.2.17r"].at(T, ne);
    const mad = r["3.2.3d"].at(T, ne) + r["2.2.17d"].at(T, ne);
    const mai = r["3.2.3i"].at(T, ne);
    // Fate of the H2+ made by 2.2.9 (quasi-steady state).
    const k14 = r["2.2.14"].at(T, ne), k12 = r["2.2.12"].at(T, ne), k11 = r["2.2.11"].at(T, ne);
    const kt = k14 + k12 + k11;
    const f14 = k14 / kt, f12 = k12 / kt, f11 = k11 / kt;
    const destroy = diss + ion + dissIon + mar + mad + mai;
    const ions = ion * (f12 + 2 * f11) + dissIon - mar + mai;
    const atoms = 2 * diss + ion * (2 * f14 + f12) + dissIon + 3 * mar + 2 * mad + mai;
    const eLoss = e * (diss * c.dissociation + ion * (c.ionisation + f12 * c.dissociativeExcitation + f11 * c.ionIonisation)
      + dissIon * c.dissociativeIonisation + mad * c.dissociativeExcitation + mai * c.ionIonisation);
    return { destroy, ions, atoms, mar, eLoss, ch: { diss, ion, dissIon, mar, mad, mai } };
  }
}
