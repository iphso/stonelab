"""Fu et al. (2022) needle-cylinder ESP with StoneLab's generic corona primitives only (blind).

    WCK_THREADS=2 python3 run.py [vi|coll|report|all] [--workers 6]

Writes cache/*.json (stage results, kept locally), results.json and results.md.

The rig (data.json "geometry"; Fu Sec. 2.1, Figs. 4-5): a grounded, water-cooled tube, 104 mm ID; on
its axis an 8 mm rod carrying 86 needles (1.2 mm shank, 10 mm long, ~150 um tip curvature) in four
directions, 42 mm between needles pointing the same way; negative DC. Tip to wall 52 - 4 - 10 = 38 mm.
Gas at 70 C (inlet), RH 7/50/90 % for the V-I, RH 67 % with fog for the collection runs.

StoneLab's corona solver is axisymmetric, so the 3-D needle array is represented twice, both built from
generic primitives (stonelab.ehd_particles):

  V-I         NeedlePlaneCell: one needle on its own axis, tip 38 mm from a grounded plane (the wall,
              unrolled), grown from an axisymmetric stand-in for the 8 mm rod at the needle potential: a
              sphere with the rod's mean curvature (radius 8 mm), chosen a priori; a 4 mm sphere and a
              plane bracket it. Lateral grounded boundary at 100 mm (an isolated needle). Array current
              = 86 x one needle (neighbour shielding ignored: an upper estimate for the same physics).
  collection  SpikedRodSection: the 8 mm rod with each row of needles smeared azimuthally into a thin
              fin whose rounded edge has the tip curvature at the tip radius (14 mm), one row per 21 mm
              (86 needles / 43 rows = 2 per row on average over the 0.90 m active length), 43 rows. A
              ring emits far less than the points it stands for (Peek onset ~20 kV), so its onset_scale
              is set, per voltage, to give the clean section the needle model's array current: a
              model-to-model closure, never a fit to the measured currents.

Physics settings (no device tier): Kaptsov injection at Peek's onset field for the tip curvature at the
inlet gas density (ehd.peek_onset_field; relative density 293.15/343.15); ion mobility from
corona_air's hydrate-equilibrium + Blanc's-law model ("cluster_blanc", valid 20-80 C to saturation;
nothing in it is fitted to corona data); Einstein ion diffusion as solve_corona's default. The
collection march (ehd_particles.march_section) uses its own defaults (potential cell flow, inertia-free
tracers, 3 coupling iterations) with 400 parcels per class; at the heavy fog load the self-consistent
quench solve (crn, adaptive_iters=16, ramp). Gas properties in the tracker are its 20 C air.

Sensitivities and diagnostics, all labelled as such in the report:
  sphere4 / plane     support stand-in bracket
  ionization          corona_onset's ionization-integral onset (Morrow-Lowke) on the cell's own field
  nouri_fit           corona_air's fitted mobility (fitted at 22 C, <= 16 g/m^3; out of range here)
  onset_informed      DIAGNOSTIC, uses the data: Peek's onset field scaled so the onset voltage equals the
                      paper's (5.2 kV at RH 7 %, 4.5 kV wet) -- shows what the V-I shape does once the
                      onset is right. The old device-based run did the same (with 4.5 kV at every RH).

Unknown inputs, scanned rather than fitted: fog mass median diameter (2, 5, 10 um, log-normal GSD 1.5,
four equal-mass classes) and fog loading (dilute: a linear collection efficiency per class; heavy:
100 g/m^3, the order of what the paper's own mass balance needs at 0.72 m/s, data.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("WCK_THREADS", "2")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
CACHE = HERE / "cache"
DATA = json.loads((HERE / "data.json").read_text())

# --- geometry (data.json "geometry") ---------------------------------------------------------------
_g = DATA["geometry"]
_e = _g["electrode"]
R_TUBE = _g["table1_tube_side_mm"]["ID"] / 2e3              # 0.052
ROD_R = _e["support_tube_diameter_mm"] / 2e3                 # 0.004
NEEDLE_L = _e["needle_length_mm"] / 1e3                      # 0.010
NEEDLE_R = _e["needle_diameter_mm"] / 2e3                    # 0.6e-3
TIP_R = _e["tip_curvature_um"] * 1e-6                        # 150e-6
N_NEEDLES = _e["n_needles"]                                  # 86
PITCH_SAME_DIR = _e["same_direction_pitch_mm"] / 1e3         # 0.042
GAP = R_TUBE - ROD_R - NEEDLE_L                              # 0.038 tip to wall
ACTIVE_L = N_NEEDLES / 4 * PITCH_SAME_DIR                    # 0.903 m
N_ROWS = N_NEEDLES // 2                                      # 43 rows, 2 needles per row on average
ROW_PITCH = ACTIVE_L / N_ROWS                                # 0.021 m
R_CELL = 0.10                                                # needle cell's lateral grounded boundary

POL = -1
T_IN = 70.0
RH_VI = (7, 50, 90)
RH_COLL = 67
MOBILITY = "cluster_blanc"
SUPPORTS = {"sphere8": 2 * ROD_R, "sphere4": ROD_R, "plane": float("inf")}
PRIMARY = "sphere8"
ONSET_MEASURED_KV = {7: DATA["onset_breakdown"]["onset_dry_kV"], 50: DATA["onset_breakdown"]["onset_wet_kV"],
                     90: DATA["onset_breakdown"]["onset_wet_kV"], 67: DATA["onset_breakdown"]["onset_wet_kV"]}
VELOCITIES = (0.72, 1.08, 1.38, 1.54)
V_COLL_KV = (0, -12, -16, -20, -22)
MMD_UM = (2.0, 5.0, 10.0)
GSD = 1.5
Z4 = np.array([-1.1503, -0.3186, 0.3186, 1.1503])           # standard-normal quantiles at 1/8 .. 7/8
DILUTE_G_M3 = 0.01                                           # per MMD: linear regime (no quench)
HEAVY = dict(U=(0.72,), V=(-12, -16, -22), mmd=(2.0, 5.0), lwc=100.0)
N_PER_CLASS = 400

# The device-based run this replaces (2026-10-25, not public): same
# needle cell from the same StoneLab primitives, a device's tier settings, and a device collector as the
# surrogate for collection. Quoted here for the comparison only.
OLD_RUN = dict(
    onset_kV=3.30,
    gm_blind={7: 1.41, 50: 1.21, 90: 1.05},
    gm_onset_informed={7: 1.15, 50: 1.03, 90: 0.91},
    trend_16kV={50: 0.61, 90: 0.45},
    coll_clean_mA={-12: 0.693, -16: 1.374, -20: 2.280, -22: 2.801},   # Nouri-fit mobility (its coll cache)
    c_implied={0.72: (54, 63), 1.08: (21, 41), 1.38: (8, 23), 1.54: (7, 15)},
    collected_dilute=">= 0.95 for MMD 2-10 um at every velocity from -12 kV",
)


def gas(rh, mobility_model=MOBILITY):
    from stonelab import corona_air
    return corona_air.corona_parameters(POL, TIP_R, T_C=T_IN, rh=rh, mobility_model=mobility_model)


def needle_cell(V_kV, rh, support=PRIMARY, onset_model="peek", onset_scale=1.0):
    from stonelab.ehd_particles import NeedlePlaneCell
    p = gas(rh)
    return NeedlePlaneCell(gap=GAP, tip_radius=TIP_R, needle_length=NEEDLE_L, needle_radius=NEEDLE_R,
                           voltage=V_kV * 1e3 if V_kV else -1.0, support_radius=SUPPORTS[support], R_cell=R_CELL,
                           rel_air_density=p.rel_air_density, onset_scale=onset_scale, onset_model=onset_model,
                           abs_humidity=p.abs_humidity)


def spiked_rod(V_kV, rh, onset_scale=1.0):
    from stonelab.ehd_particles import SpikedRodSection
    p = gas(rh)
    return SpikedRodSection(R=R_TUBE, rod_radius=ROD_R, tip_radius_from_axis=ROD_R + NEEDLE_L, tip_radius=TIP_R,
                            period=ROW_PITCH, n_periods=N_ROWS, voltage=V_kV * 1e3 if V_kV else -1.0,
                            mobility=p.mobility, rel_air_density=p.rel_air_density, onset_scale=onset_scale)


# ---------------------------------------------------------------------------------------------------
# V-I
# ---------------------------------------------------------------------------------------------------

VARIANTS = {   # name: (support, onset_model, mobility_model, onset informed)
    "sphere8": (PRIMARY, "peek", MOBILITY, False),
    "sphere4": ("sphere4", "peek", MOBILITY, False),
    "plane": ("plane", "peek", MOBILITY, False),
    "ionization": (PRIMARY, "ionization", MOBILITY, False),
    "nouri_fit": (PRIMARY, "peek", "nouri_fit", False),
    "onset_informed": (PRIMARY, "peek", MOBILITY, True),
}


def onset_job(job):
    rh, var = job["rh"], job["variant"]
    support, om, _, _ = VARIANTS[var]
    return job["key"], needle_cell(-1.0, rh, support, om).onset_voltage() / 1e3


def vi_job(job):
    from stonelab.ehd import solve_corona
    t0 = time.time()
    rh, V, var = job["rh"], job["V_kV"], job["variant"]
    support, om, mob, _ = VARIANTS[var]
    cell = needle_cell(V, rh, support, om, job.get("onset_scale", 1.0))
    s = solve_corona(cell.build()[1], gas(rh, mob).mobility, POL)
    return job["key"], dict(I_mA=abs(s.current_emitted) * N_NEEDLES * 1e3, converged=bool(s.converged),
                            wall_s=time.time() - t0)


def run_pool(fn, jobs, workers, label):
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): j["key"] for j in jobs}
        for n, f in enumerate(as_completed(futs)):
            k, r = f.result()
            out[k] = r
            print(f"  {label} [{n + 1}/{len(jobs)}] {k}: {r}", flush=True)
    return out


def vi_voltages(rh):
    c = DATA["fig6_VI"]["curves"].get(str(rh))
    if c is None:
        return [v for v in V_COLL_KV if v]
    return [v for v in c["V_kV"] if v < -1]


def stage_vi(workers):
    rhs = (*RH_VI, RH_COLL)
    on_jobs = [dict(key=f"{rh}|{v}", rh=rh, variant=v) for rh in rhs for v in VARIANTS if v not in ("onset_informed", "nouri_fit")]
    onsets = run_pool(onset_job, on_jobs, workers, "onset")
    for rh in rhs:
        onsets[f"{rh}|onset_informed"] = ONSET_MEASURED_KV[rh]
        onsets[f"{rh}|nouri_fit"] = onsets[f"{rh}|sphere8"]
    jobs = []
    for rh in rhs:
        variants = VARIANTS if rh != RH_COLL else ("sphere8", "ionization", "onset_informed")
        for v in variants:
            for V in vi_voltages(rh):
                j = dict(key=f"{rh}|{v}|{V}", rh=rh, V_kV=V, variant=v)
                if VARIANTS[v][3]:
                    j["onset_scale"] = ONSET_MEASURED_KV[rh] / onsets[f"{rh}|sphere8"]
                jobs.append(j)
    jobs.sort(key=lambda j: j["V_kV"])          # high voltage first (slowest)
    res = run_pool(vi_job, jobs, workers, "VI")
    params = {}
    for rh in rhs:
        p, pn = gas(rh), gas(rh, "nouri_fit")
        params[str(rh)] = dict(mobility=float(p.mobility), mobility_nouri_fit=float(pn.mobility),
                               onset_field=float(p.onset_field), abs_humidity=float(p.abs_humidity),
                               rel_air_density=float(p.rel_air_density))
    out = dict(onset_kV=onsets, I=res, gas=params)
    (CACHE / "vi.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------------------------------

def section_current_mA(V_kV, scale):
    from stonelab.ehd import solve_corona
    sec = spiked_rod(V_kV, RH_COLL, scale)
    s = solve_corona(sec.build()[1], sec.mobility, POL)
    return abs(s.current_emitted) * N_ROWS * 1e3


def match_job(job):
    """onset_scale of the spiked-rod section whose clean current equals the needle array's (bisection in log)."""
    V, target = job["V_kV"], job["I_target_mA"]
    lo, hi = np.log(0.05), np.log(1.0)
    I = np.nan
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        I = section_current_mA(V, np.exp(mid))
        if abs(I / target - 1) < 3e-3:
            break
        lo, hi = (mid, hi) if I > target else (lo, mid)
    return job["key"], dict(onset_scale=float(np.exp(mid)), I_section_mA=float(I), I_target_mA=target)


def fog_classes(mmd_um):
    """Four equal-mass classes of a log-normal (mass median diameter mmd, GSD 1.5): radii (m), mass fractions."""
    return mmd_um * 1e-6 * GSD ** Z4 / 2, np.full(4, 0.25)


def coll_job(job):
    from stonelab.ehd_particles import march_section
    t0 = time.time()
    U, V, scale = job["U"], job["V_kV"], job["onset_scale"]
    sec = spiked_rod(V, RH_COLL, scale if V else 1.0)
    radii, mfrac, mmd_of = [], [], []
    for mmd in job["mmd"]:
        r, w = fog_classes(mmd)
        radii += list(r)
        mfrac += list(w)
        mmd_of += [mmd] * 4
    radii, mfrac = np.array(radii), np.array(mfrac)
    m_drop = 1000.0 * 4 / 3 * np.pi * radii ** 3
    n_conc = job["lwc"] * 1e-3 * mfrac / m_drop
    kw = dict(crn=True, adaptive_iters=16, crn_coupling="ramp") if job["heavy"] else {}
    sr = march_section(sec, POL, U, radii, n_conc, n_per_class=N_PER_CLASS, seed=0, **kw)
    return job["key"], dict(job=job, radii=radii.tolist(), mass_frac=mfrac.tolist(), mmd_of=mmd_of,
                            collected_frac=np.asarray(sr.collected_frac).tolist(),
                            emitter_frac=np.asarray(sr.emitter_frac).tolist(),
                            escaped_frac=np.asarray(sr.escaped_frac).tolist(),
                            current_mA=float(abs(np.sum([q["emitted"] for q in sr.periods]))) * 1e3,
                            clean_current_mA=float(abs(sr.current_no_mist)) * N_ROWS * 1e3,
                            converged=bool(all(q["converged"] for q in sr.periods)), wall_s=time.time() - t0)


def stage_coll(vi, workers):
    m_jobs = [dict(key=str(V), V_kV=V, I_target_mA=vi["I"][f"{RH_COLL}|sphere8|{V}"]["I_mA"]) for V in V_COLL_KV if V]
    match = run_pool(match_job, m_jobs, workers, "match")
    jobs = []
    for U in VELOCITIES:
        for V in V_COLL_KV:
            jobs.append(dict(key=f"dilute|{U}|{V}", U=U, V_kV=V, mmd=list(MMD_UM), lwc=DILUTE_G_M3, heavy=False,
                             onset_scale=match[str(V)]["onset_scale"] if V else None))
    for U in HEAVY["U"]:
        for V in HEAVY["V"]:
            for mmd in HEAVY["mmd"]:
                jobs.append(dict(key=f"heavy|{U}|{V}|{mmd}", U=U, V_kV=V, mmd=[mmd], lwc=HEAVY["lwc"], heavy=True,
                                 onset_scale=match[str(V)]["onset_scale"]))
    jobs.sort(key=lambda j: (not j["heavy"], j["V_kV"] == 0))
    res = run_pool(coll_job, jobs, workers, "coll")
    out = dict(match=match, runs=res)
    (CACHE / "coll.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=["vi", "coll", "report", "all"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    if a.stage in ("vi", "all"):
        stage_vi(a.workers)
    if a.stage in ("coll", "all"):
        stage_coll(json.loads((CACHE / "vi.json").read_text()), a.workers)
    if a.stage in ("report", "all"):
        import report
        report.write()


if __name__ == "__main__":
    main()
