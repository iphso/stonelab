"""Reference fixtures for test/spray/tower.test.ts: a generic spray tower (tube of radius 0.1 m, a 0.6 m
spray section under 0.4 m of plain tube, 1.5 m/s of air carrying a mist, one cold axial spray) through the
Python reference stonelab.spray_cfd.SprayCFD, built directly.
  tower_<case>.json   deterministic cases (no spray: no random numbers): fields + outer history
  tower_<case>.json   spray cases at seeds 0, 1, 2 (outlet scalars only; the port draws its own random numbers)

Cases (the base inlet: saturated at 35 C, 2 g/m^3 of 15 um mist):
  adiabatic          base inlet, adiabatic wall
  cooled             base inlet, wall 10 W/m^2K to 25 C
  mist5              5 um mist, cooled wall (the fine mist the 2026-10 port lost from outer iteration 2 on)
  hot40              saturated at 40 C, cooled wall
  subsat             RH 0.7 at 35 C, adiabatic wall: the inlet mist evaporates (the adiabatic-saturation envelope,
                     the mist solved with the vapor)
  options            cooled, with the wall-transfer options on: molecular_props="local", film_resistance,
                     mist_phoresis
  spray              base inlet, one cold axial spray
  spray_hot40_mist5  saturated at 40 C with 5 um mist, the same spray
  spray_subsat       RH 0.7 at 35 C, the same spray

The reference is src/stonelab as checked out (its last commit is stored in each fixture). From packages/physics:
    PYTHONPATH=../../src ../../.venv/bin/python test/spray/make_tower_fixtures.py [case ...]
(DET_ONLY=1: skip the spray cases)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from stonelab.spray_cfd import CFDConfig, SprayCFD
from stonelab.spray_tower import Injector, Inlet

OUT = Path(__file__).parent / "fixtures"
OUT.mkdir(exist_ok=True)
TOWER = dict(R=0.1, Ls=0.6, L=1.0)
INLET = dict(U=1.5, T_C=35.0, RH=1.0, lwc_kg_m3=2e-3, mist_mmd=15e-6, mist_gsd=1.6, ccn_per_m3=3e8)
SPRAY = dict(z=0.5, flow_kg_s=0.02, T_C=15.0, d_mmd=300e-6, gsd=1.5, v0=10.0, cone_half_angle_deg=30.0)
NUM = dict(nr=20, dz=0.015, n_mist_bins=4, n_spray_bins=4, n_per_bin=150, outer_iters=40, min_outer=12,
           simple_first=80, simple_per_outer=15, relax_src=0.5, tol=5e-4)
COOL = dict(wall_U=10.0, T_amb=25.0)
DET = {
    "adiabatic": (dict(), dict(outer_iters=2)),
    "cooled": (dict(), dict(outer_iters=4, **COOL)),
    "mist5": (dict(mist_mmd=5e-6), dict(outer_iters=6, **COOL)),
    "hot40": (dict(T_C=40.0), dict(outer_iters=6, **COOL)),
    "subsat": (dict(RH=0.7), dict(outer_iters=6)),
    "options": (dict(), dict(outer_iters=6, molecular_props="local", film_resistance=True, mist_phoresis=True, **COOL)),
}
SPRAYS = {
    "spray": dict(),
    "spray_hot40_mist5": dict(T_C=40.0, mist_mmd=5e-6),
    "spray_subsat": dict(RH=0.7),
}
COMMIT = subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", "src/stonelab"], capture_output=True, text=True,
                        cwd=Path(__file__).resolve().parents[4]).stdout.strip()


def build(inlet, cfg, spray):
    inj = [Injector(**SPRAY)] if spray else []
    return SprayCFD(TOWER["R"], TOWER["Ls"], TOWER["L"], Inlet(**inlet), inj, CFDConfig(**cfg))


def scalars(o):
    return {k: float(v) for k, v in o.items() if v is not None and np.ndim(v) == 0 and not isinstance(v, (dict, str))}


want = set(sys.argv[1:])
for name, (inl, extra) in DET.items():
    if want and name not in want:
        continue
    inlet, cfg = dict(INLET, **inl), dict(NUM, **extra)
    cfd = build(inlet, cfg, False)
    t = time.time()
    res = cfd.solve()
    out = dict(reference=COMMIT, tower=TOWER, inlet=inlet, cfd=cfg, nr=int(cfd.nr), nz=int(cfd.nz), seconds=time.time() - t,
               history=[float(x) for x in res.diag["history"]], outlet=scalars(res.outlet),
               diag=dict(water_residual=float(res.diag["water_residual"]), energy_residual=float(res.diag["energy_residual"]),
                         max_supersat=float(res.diag["max_supersat"])),
               T=res.fields["T"].ravel().tolist(), w=res.fields["w"].ravel().tolist(), u=res.fields["u"].ravel().tolist(),
               l=cfd.l.ravel().tolist(), M=cfd.M.ravel().tolist(), N=cfd.N.ravel().tolist(), film_T=cfd.film_state["T"].tolist(),
               film_G=np.asarray(cfd.film_state["Gout"]).tolist())
    (OUT / f"tower_{name}.json").write_text(json.dumps(out))
    print(name, f"{out['seconds']:.1f}s", out["history"][-1], out["outlet"]["vapor_removed_frac"], out["outlet"]["T_out"],
          "water", out["diag"]["water_residual"], flush=True)

if os.environ.get("DET_ONLY"):
    sys.exit()
for name, inl in SPRAYS.items():
    if want and name not in want:
        continue
    inlet = dict(INLET, **inl)
    runs = []
    for seed in (0, 1, 2):
        cfg = dict(NUM, seed=seed)
        cfd = build(inlet, cfg, True)
        t = time.time()
        res = cfd.solve()
        runs.append(dict(seed=seed, seconds=time.time() - t, outlet=scalars(res.outlet), spray_fates=res.outlet["spray_fates"],
                         n_outer=res.diag["n_outer"], water_residual=float(res.diag["water_residual"]),
                         energy_residual=float(res.diag["energy_residual"]), status=res.diag["convergence"]["status"]))
        print(name, seed, f"{runs[-1]['seconds']:.1f}s", "vap", round(res.outlet["vapor_removed_frac"], 5),
              "Tout", round(res.outlet["T_out"], 4), "dp", round(res.outlet["dp_Pa"], 3), "n_outer", res.diag["n_outer"],
              res.diag["convergence"]["status"], "water", f"{res.diag['water_residual']:.1e}", flush=True)
    (OUT / f"tower_{name}.json").write_text(json.dumps(dict(reference=COMMIT, tower=TOWER, inlet=inlet, spray=SPRAY, cfd=NUM, runs=runs)))
