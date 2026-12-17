"""Phase-2 validation of Solver3D (docs/solver3d.md): the gas side of a real tube, then the spray.

    PYTHONPATH=src python3 validation/solver3d_phase2/run.py --cases wmles[,settle,rain] [--gpu 1] [--report]

Runs go to $SOLVER3D_RUNS (default validation/solver3d_phase2/runs, git-ignored) and through the
run store (design_id set) when STONELAB_RECORD is on. Rungs:
  wmles   equilibrium wall-modelled LES of the periodic pipe at Re_tau = 550 and 1000 against
          El Khoury et al. (2013): U_b+ (the friction factor) and the outer profile, at
          N = 32/48/64 cells per diameter, plus the same grids without the wall model
  settle  an isolated settling drop: the self-induced-velocity correction
  rain    the drag source under refinement: a 500 um spray raining against a 0.8 m/s updraft
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "solver3d_phase1"))

from stonelab import runstore  # noqa: E402
from stonelab.solver3d import load_run, radial_profiles, run_solver3d, snapshot  # noqa: E402

RUNS = Path(os.environ.get("SOLVER3D_RUNS", HERE / "runs"))
DATA1 = HERE.parent / "solver3d_phase1" / "data"


def box(n_diam: int, pad: int = 4, multiple: int = 16) -> int:
    return int(math.ceil((n_diam + pad) / multiple) * multiple)


def load_dns(re_tau: int) -> dict:
    f = DATA1 / f"elkhoury2013_retau{re_tau}_Re_1.dat"
    txt = f.read_text()
    rows = [list(map(float, l.split())) for l in txt.splitlines() if l.strip() and l[0] not in "%Ru"]
    a = np.array(rows)
    a = a[np.argsort(a[:, 1])]
    return {"yplus": a[:, 1], "U": a[:, 2], "uzz": a[:, 6], "re_tau": float(txt.split("Re_tau =")[1].split()[0]),
            "Ub_plus": 1.0 / float(txt.split("u_tau/U_b =")[1].split()[0])}


def get_run(cfg: dict, gpu: str, design_id: str):
    out = RUNS / cfg["name"]
    if (out / "outputs.json").exists() and (out / "input.json").exists() and json.loads((out / "input.json").read_text()) == cfg:
        return load_run(out)
    t0 = time.time()
    print(f"running {cfg['name']} ...", flush=True)
    with runstore.recording(design_id=design_id, tags=["solver3d_phase2"]):
        run = run_solver3d(cfg, out, gpu=gpu)
    print(f"  {cfg['name']}: {time.time() - t0:.0f} s ({run.outputs['status']})", flush=True)
    return run


# ------------------------------------------------------------------------------------------- WMLES
def wm_config(re_tau: int, N: int, wm: bool, t_end: float = 25.0, stats_start: float = 12.0, sgs: str = "vreman") -> dict:
    dns = load_dns(re_tau)
    h = 2.0 / N
    hz = 2 * h
    nx = box(N)
    nz = int(round(12.0 / hz))
    nz += nz % 2
    return {
        "name": f"pipe{re_tau}_N{N}_{'wm' if wm else 'noslip'}_{sgs}",
        "grid": {"nx": nx, "ny": nx, "nz": nz, "h": h, "hz": hz},
        "geometry": {"tube": {"radius": 1.0}},
        "fluid": {"nu": 1.0 / re_tau},
        "forcing": {"fz": 2.0},
        "sgs": {"model": sgs},
        "wallModel": {"type": "equilibrium" if wm else "none", "matchCells": 2.5},
        "init": {"type": "turbulent", "bulk": round(dns["Ub_plus"], 2), "amplitude": 0.3, "seed": 3},
        "time": {"tEnd": t_end, "cfl": 0.8, "statsStart": stats_start, "statsEvery": 10, "diagEvery": 200, "stepsPerSubmit": 20},
        "poisson": {"maxIter": 40, "tol": 1e-5, "preSmooth": 2},
    }


def analyse_wm(run, re_tau: int) -> dict:
    dns = load_dns(re_tau)
    p = radial_profiles(run)
    r = p["r"]
    ok = np.isfinite(p["W"])
    rr = np.concatenate([[0.0], r[ok], [1.0]])
    UU = np.concatenate([[p["W"][ok][0]], p["W"][ok], [0.0]])
    Ub = float(2 * np.trapezoid(UU * rr, rr))
    yp = (1 - r[ok]) * re_tau
    U = p["W"][ok]
    ym = run.config["wallModel"]["matchCells"] * run.config["grid"]["h"] * re_tau
    outer = yp >= ym
    err = U[outer] - np.interp(yp[outer], dns["yplus"], dns["U"])
    return {"re_tau": re_tau, "N": int(round(2 / run.config["grid"]["h"])), "wm": run.config["wallModel"]["type"],
            "h_plus": run.config["grid"]["h"] * re_tau, "Ub_plus": Ub, "Ub_plus_dns": dns["Ub_plus"], "Ub_rel": Ub / dns["Ub_plus"] - 1,
            "Uc_plus": float(U[0]), "Uc_plus_dns": float(dns["U"][-1]),
            "U_outer_max_abs_err": float(np.max(np.abs(err))) if err.size else None,
            "cells": run.outputs["cells"], "msPerStep": run.outputs["msPerStep"], "runSeconds": run.outputs["runSeconds"],
            "statsSamples": run.outputs["statsSamples"], "status": run.outputs["status"],
            "profile": {"yplus": yp.tolist(), "U": U.tolist()}}


# ------------------------------------------------------------------------------------- settling
AIR = dict(nu=1.5e-5, rho=1.2)
MU = AIR["nu"] * AIR["rho"]


def terminal_velocity(d: float, rho_l: float = 998.0) -> float:
    """Schiller-Naumann terminal velocity in still air (fixed point)."""
    v = 0.1
    for _ in range(200):
        re = AIR["rho"] * v * d / MU
        v = rho_l * d * d * 9.81 / (18 * MU * (1 + 0.15 * re ** 0.687))
    return v


def settle_config(d: float, ratio: float, mode: str) -> dict:
    """One drop pinned at a third of an open tube, in a plug upflow at its terminal speed:
    mode "oneway" (reference), "twoway" (corrected) or "raw" (two-way, no correction)."""
    h = ratio * d
    vt = terminal_velocity(d)
    nx = 64
    nz = 64
    return {
        "name": f"settle_d{int(round(d * 1e6))}_r{ratio:g}_{mode}",
        "grid": {"nx": nx, "ny": nx, "nz": nz, "h": h, "hz": h, "periodicZ": False},
        "geometry": {"tube": {"radius": 24 * h}},
        "fluid": AIR,
        "gravity": [0.0, 0.0, -9.81],
        "sgs": {"model": "none"},
        "inflow": {"profile": "plug", "bulk": vt},
        "init": {"type": "zero"},
        "spray": {"injectors": [], "single": {"x": [0.0, 0.0, (nz - 1) * h / 3], "v": [0.0, 0.0, 0.0], "a": d / 2, "wt": 1.0},
                  "pinned": True, "twoWay": mode != "oneway", "selfCorrection": mode == "twoway"},
        "time": {"tEnd": min(2.5, max(1.0, 0.6 * (24 * h) ** 2 / AIR["nu"] / 50)), "diagEvery": 50, "stepsPerSubmit": 50},
        "output": {"fields": False},
    }


# ------------------------------------------------------------------------- drag-source convergence
def rain_config(N: int, self_corr: bool = True) -> dict:
    """A 500 um axial spray (0.2 kg/s, v0 4.8 m/s) raining down a 0.4 m tube against a developed 0.8 m/s
    updraft (precursor inflow, WMLES): the hold-up and the pressure drop it puts on the gas, at N cells
    across the diameter. Isothermal, no heat or mass exchange (the axisymmetric dp_budget case)."""
    D, L = 0.4, 2.5
    h = D / N
    hz = 2 * h
    nx = box(N)
    nz = int(round(L / hz)) + 1
    return {
        "name": f"rain_N{N}{'' if self_corr else '_raw'}",
        "grid": {"nx": nx, "ny": nx, "nz": nz + nz % 2, "h": h, "hz": hz, "periodicZ": False},
        "geometry": {"tube": {"radius": D / 2}},
        "fluid": {"nu": 1.6e-5, "rho": 1.15},
        "gravity": [0.0, 0.0, -9.81],
        "sgs": {"model": "vreman"},
        "wallModel": {"type": "equilibrium", "matchCells": 2.5},
        "inflow": {"profile": "precursor", "bulk": 0.8, "precursorLength": 3 * D, "precursorSpinup": 6.0},
        "init": {"type": "turbulent", "bulk": 0.8, "amplitude": 0.1, "seed": 5},
        "spray": {"injectors": [{"z": 1.2, "flowKgS": 0.2, "T": 20.0, "dMmd": 500e-6, "gsd": 1.3, "v0": 4.8, "coneHalfAngleDeg": 30.0}],
                  "classes": 2, "perStep": 8, "tMax": 20.0, "selfCorrection": self_corr},
        "time": {"tEnd": 8.0, "cfl": 0.8, "statsStart": 4.0, "statsEvery": 5, "diagEvery": 200, "stepsPerSubmit": 20},
        "poisson": {"maxIter": 40, "tol": 1e-5, "preSmooth": 2},
    }


def analyse_rain(run) -> dict:
    f = run.fields
    z = f["grid/cart/z"].astype(float)
    p = f["stats/z/p"].astype(float)
    n = len(z)
    dp = float(np.mean(p[1:4]) - np.mean(p[n - 5:n - 2]))
    fates = run.outputs["spray"]["fatesKg"]
    tot = {k: sum(c[k] for c in fates) for k in fates[0]}
    hold = run.outputs.get("holdup") or {}
    return {"N": int(round(0.4 / run.config["grid"]["h"])), "dp_Pa": dp * run.config["fluid"]["rho"],
            "holdup_kg": hold.get("kg"), "holdup_weight_Pa": hold.get("weightPa"),
            "fates_kg": tot, "injected_kg": run.outputs["spray"]["injectedKg"], "cells": run.outputs["cells"],
            "msPerStep": run.outputs["msPerStep"], "status": run.outputs["status"]}


def save(path: Path, key: str, value) -> None:
    """Merge one rung's results into results.json (several batches may run at once: re-read, update the
    key, write -- a whole-file write from a stale copy had erased the other batches' rows)."""
    import fcntl
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cur = json.loads(path.read_text()) if path.exists() else {}
        cur[key] = value
        path.write_text(json.dumps(cur, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="wmles")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--wm-n", default="32,40,48,56,64")
    a = ap.parse_args()
    if not a.report:
        print(f"solver snapshot: {snapshot()}", flush=True)
    path = HERE / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    cases = a.cases.split(",")
    if not a.report and "wmles" in cases:
        rows = results.get("wmles", {}).get("rows", [])
        plan = [(rt, N, True) for rt in (550, 1000) for N in map(int, a.wm_n.split(","))] + [(rt, 64, False) for rt in (550, 1000)]
        for rt, N, wm in plan:
            row = analyse_wm(get_run(wm_config(rt, N, wm), a.gpu, f"pipe-retau{rt}"), rt)
            rows = [r for r in rows if not (r["re_tau"] == rt and r["N"] == N and r["wm"] == row["wm"])] + [row]
            results["wmles"] = {"rows": sorted(rows, key=lambda r: (r["re_tau"], r["wm"], r["N"]))}
            save(path, "wmles", results["wmles"])
    if not a.report and "settle" in cases:
        rows = []
        for d in (50e-6, 200e-6):
            for ratio in (2, 4, 8, 16):
                out = {}
                for mode in ("oneway", "twoway", "raw"):
                    r = get_run(settle_config(d, ratio, mode), a.gpu, "settling-drop")
                    p0 = r.outputs["spray"]["parcel0"]
                    out[mode] = float(np.mean(p0["vz"][-5:]))
                vt = terminal_velocity(d)
                rows.append({"d_um": d * 1e6, "h_over_d": ratio, "vt": vt, "sigma_over_a": r.outputs["spray"]["sigma"] / (d / 2),
                             "vp_oneway": out["oneway"], "vt_corrected": vt + out["oneway"] - out["twoway"], "vt_raw": vt + out["oneway"] - out["raw"],
                             "err_corrected": (out["oneway"] - out["twoway"]) / vt, "err_raw": (out["oneway"] - out["raw"]) / vt})
                results["settle"] = {"rows": rows}
                save(path, "settle", results["settle"])
    if not a.report and "rain" in cases:
        rows = []
        for N in (32, 48, 64):
            rows.append(analyse_rain(get_run(rain_config(N), a.gpu, "rain-axial-500um")))
            results["rain"] = {"rows": rows}
            save(path, "rain", results["rain"])
    from report import write_report  # noqa: E402

    write_report(json.loads(path.read_text()) if path.exists() else results, HERE)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
