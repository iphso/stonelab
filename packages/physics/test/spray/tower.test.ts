/** A generic spray tower (fixtures from make_tower_fixtures.py: R 0.1 m, 0.6 m spray section under 0.4 m of
 * plain tube, air with a mist, one cold axial spray) against stonelab.spray_cfd.SprayCFD as checked out when the
 * fixtures were made (each fixture stores the commit). Cases: the base inlet (saturated at 35 C, 15 um mist), a 5 um
 * mist, a saturated 40 C inlet, a sub-saturated (RH 0.7) inlet, and the opt-in wall-transfer options. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type CFDConfig, SprayCFD } from "../../src/spray/cfd";
import type { Injector, Inlet } from "../../src/spray/thermo";

const load = (n: string) => JSON.parse(readFileSync(new URL(`fixtures/tower_${n}.json`, import.meta.url), "utf8"));
const relMax = (a: ArrayLike<number>, b: number[]) => { let num = 0, den = 0; for (let i = 0; i < b.length; i++) { num = Math.max(num, Math.abs(a[i] - b[i])); den = Math.max(den, Math.abs(b[i])); } return den > 0 ? num / den : num; };
/** relMax of the mist number over the cells holding more than 1e-4 of a bin's largest mass: where a bin has
 * evaporated (M ~ 1e-12) its number is capped at M / m(A_MIST_MIN), i.e. it follows the round-off in M. */
const relMaxN = (N: ArrayLike<number>, M: ArrayLike<number>, refN: number[], refM: number[], nc: number) => {
  let r = 0;
  for (let b = 0; b < refN.length / nc; b++) {
    let mMax = 0, num = 0, den = 0;
    for (let k = 0; k < nc; k++) mMax = Math.max(mMax, refM[b * nc + k]);
    for (let k = 0; k < nc; k++) {
      const t = b * nc + k;
      den = Math.max(den, refN[t]);
      if (refM[t] > 1e-4 * mMax && M[t] > 1e-4 * mMax) num = Math.max(num, Math.abs(N[t] - refN[t]));
    }
    if (den > 0) r = Math.max(r, num / den);
  }
  return r;
};
const camel = (kw: Record<string, number | string | boolean>): Partial<CFDConfig> => ({
  nr: kw.nr, dz: kw.dz, nMistBins: kw.n_mist_bins, nSprayBins: kw.n_spray_bins, nPerBin: kw.n_per_bin, outerIters: kw.outer_iters,
  minOuter: kw.min_outer, simpleFirst: kw.simple_first, simplePerOuter: kw.simple_per_outer, relaxSrc: kw.relax_src, tol: kw.tol,
  ...(kw.seed !== undefined ? { seed: kw.seed } : {}), ...(kw.wall_U !== undefined ? { wallU: kw.wall_U } : {}),
  ...(kw.T_amb !== undefined ? { TAmb: kw.T_amb } : {}),
  ...(kw.molecular_props !== undefined ? { molecularProps: kw.molecular_props } : {}),
  ...(kw.film_resistance !== undefined ? { filmResistance: kw.film_resistance } : {}),
  ...(kw.mist_phoresis !== undefined ? { mistPhoresis: kw.mist_phoresis } : {}),
} as Partial<CFDConfig>);
function build(ref: { tower: { R: number; Ls: number; L: number }; inlet: Record<string, number>; spray?: Record<string, number> }, cfg: Partial<CFDConfig>) {
  const i = ref.inlet, s = ref.spray;
  const inlet: Inlet = { U: i.U, T_C: i.T_C, RH: i.RH, lwcKgM3: i.lwc_kg_m3, mistMmd: i.mist_mmd, mistGsd: i.mist_gsd, ccnPerM3: i.ccn_per_m3 };
  const inj: Injector[] = s ? [{ z: s.z, flowKgS: s.flow_kg_s, T_C: s.T_C, dMmd: s.d_mmd, gsd: s.gsd, v0: s.v0, coneHalfAngleDeg: s.cone_half_angle_deg }] : [];
  return new SprayCFD(ref.tower.R, ref.tower.Ls, ref.tower.L, inlet, inj, cfg);
}

describe("spray tower vs stonelab.spray_cfd, no spray (no random numbers)", () => {
  for (const name of ["adiabatic", "cooled", "mist5", "hot40", "subsat", "options"]) {
    it(name, () => {
      const ref = load(name);
      const cfd = build(ref, camel(ref.cfd));
      expect([cfd.nr, cfd.nz]).toEqual([ref.nr, ref.nz]);
      const t0 = performance.now();
      const res = cfd.solve();
      const dh = res.diag.history.map((h, k) => Math.abs(h / ref.history[k] - 1));
      console.log(`${name}: ${((performance.now() - t0) / 1e3).toFixed(1)} s (py ${ref.seconds.toFixed(1)} s); w_out history rel err ${dh.map(x => x.toExponential(1)).join(" ")}; ` +
        `T ${relMax(res.fields.T, ref.T).toExponential(1)} w ${relMax(res.fields.w, ref.w).toExponential(1)} u ${relMax(res.fields.u, ref.u).toExponential(1)} ` +
        `M ${relMax(cfd.M, ref.M).toExponential(1)} N ${relMaxN(cfd.N, cfd.M, ref.N, ref.M, cfd.nr * cfd.nz).toExponential(1)} l ${relMax(cfd.l, ref.l).toExponential(1)} filmT ${relMax(cfd.filmState.T, ref.film_T).toExponential(1)}; vapor removed ${res.outlet.vaporRemovedFrac} (py ${ref.outlet.vapor_removed_frac})`);
      // Not round-off but eps x condition number: the graded radial grid gives systems with cond ~1e8, so two
      // backward-stable solvers with different pivot orders (SuperLU vs the frontal LU) agree to ~1e-8.
      expect(dh.length).toBe(ref.history.length);
      for (const x of dh) expect(x).toBeLessThan(1e-6);
      expect(relMax(res.fields.T, ref.T)).toBeLessThan(1e-6);
      expect(relMax(res.fields.w, ref.w)).toBeLessThan(1e-6);
      expect(relMax(res.fields.u, ref.u)).toBeLessThan(1e-6);
      // The mist in the wall cells piles up and evaporates in turns from sweep to sweep, amplifying a 1e-9 change of w
      // to ~5e-4 of the mist field in four sweeps -- the Python reference itself, perturbed by 1e-9, moves this far
      // (w, T, u and the film stay at 1e-8). Mist number and mass: within 2e-3 of the field's max.
      expect(relMax(cfd.M, ref.M)).toBeLessThan(2e-3);
      expect(relMaxN(cfd.N, cfd.M, ref.N, ref.M, cfd.nr * cfd.nz)).toBeLessThan(2e-3);
      expect(relMax(cfd.filmState.T, ref.film_T)).toBeLessThan(1e-6);
      expect(relMax(cfd.l, ref.l)).toBeLessThan(1e-6);
      expect(Math.abs(res.outlet.vaporRemovedFrac - ref.outlet.vapor_removed_frac)).toBeLessThan(1e-6 * Math.max(Math.abs(ref.outlet.vapor_removed_frac), 1e-3));
      expect(Math.abs(res.diag.waterResidual - ref.diag.water_residual)).toBeLessThan(1e-6);
    }, 600_000);
  }
});

/** The port uses its own random streams: it must land within the reference's seed-to-seed spread, plus a margin. */
describe("spray tower with a cold spray vs stonelab.spray_cfd at three seeds", () => {
  for (const name of ["spray", "spray_hot40_mist5", "spray_subsat"]) {
    it(name, () => {
      const ref = load(name);
      const t0 = performance.now();
      const res = build(ref, camel(ref.cfd)).solve();
      const py = (k: string) => (ref.runs as { outlet: Record<string, number> }[]).map(r => r.outlet[k]);
      const show = (k: string, v: number) => `${k} ${v.toFixed(5)} [py ${py(k).map(x => x.toFixed(5)).join(" ")}]`;
      const o = res.outlet;
      console.log(`${name}: ${((performance.now() - t0) / 1e3).toFixed(1)} s (py ${ref.runs[0].seconds.toFixed(1)} s), outer ${res.diag.nOuter} ${res.diag.convergence?.status}; ` +
        `${show("vapor_removed_frac", o.vaporRemovedFrac)} ${show("T_out", o.T_out)} ${show("dp_Pa", o.dpPa)} ` +
        `${show("fog_out", o.fogOut)} ${show("film_drain", o.filmDrain)} water residual ${res.diag.waterResidual.toExponential(1)}`);
      const within = (v: number, k: string, abs: number, xs = py(k)) => {
        const lo = Math.min(...xs), hi = Math.max(...xs), pad = Math.max(hi - lo, abs);
        expect(v, k).toBeGreaterThan(lo - pad); expect(v, k).toBeLessThan(hi + pad);
      };
      within(o.vaporRemovedFrac, "vapor_removed_frac", 0.003);
      within(o.T_out, "T_out", 0.05);
      within(o.dpPa, "dp_Pa", 0.5);
      within(o.mistOut / o.totalIn, "mist_out_frac", 0.003, py("mist_out").map((m, i) => m / py("total_in")[i]));
      expect(Math.abs(res.diag.waterResidual)).toBeLessThan(5e-3);
    }, 900_000);
  }
});
