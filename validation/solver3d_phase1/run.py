"""Phase-1 validation of the 3D WebGPU gas core (packages/physics/src/solver3d, docs/solver3d.md).

    PYTHONPATH=src python3 validation/solver3d_phase1/run.py [--cases poiseuille,swirl,pipe180]
                                                            [--gpu 1] [--report]

Runs (each a Node/Dawn subprocess, stonelab.solver3d.run_solver3d) go to $SOLVER3D_RUNS (default:
validation/solver3d_phase1/runs, git-ignored: the fields are large); a finished run is reused.

Rungs, all in the immersed (Cartesian, Shortley-Weller) cylinder, periodic in z:
  poiseuille  laminar pipe flow at N = 16/32/64 cells across the diameter: velocity error against
              w = G/(4 nu) (R^2 - r^2) and its convergence order; the same runs carry a passive
              scalar with the periodic uniform-wall-heat-flux source, checked against the exact
              fully developed Nu = 48/11
  swirl       the slowest viscous swirl mode u_theta = J1(j11 r/R) e^{-nu j11^2 t/R^2}: decay rate of
              the kinetic energy (the cross-plane velocity at the curved wall, and the pressure)
  pipe180     turbulent pipe at Re_tau = 180 (constant pressure gradient), WALE LES at N = 48 and 64
              and near-DNS resolution at N = 128 cells per diameter, against the DNS of El Khoury et
              al. (2013): bulk velocity U_b+ (equivalently the friction factor), the mean profile
              U+(y+), and the rms / shear-stress profiles; plus the GPU time per flow-through
Writes results.json and results.md here.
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

from stonelab.solver3d import MASK_CENTRE, MASK_W, load_run, radial_profiles, run_solver3d  # noqa: E402

RUNS = Path(os.environ.get("SOLVER3D_RUNS", HERE / "runs"))
J11 = 3.8317059702075125
NU_UHF = 48.0 / 11.0
DNS_FILE = HERE / "data" / "elkhoury2013_retau180_Re_1.dat"


def box(n_diam: int, pad: int = 4, multiple: int = 8) -> int:
    """Cells across the box: the diameter plus a solid margin, rounded up so the multigrid halves cleanly."""
    return int(math.ceil((n_diam + pad) / multiple) * multiple)


# --------------------------------------------------------------------------------------------- laminar
def poiseuille_config(N: int) -> dict:
    h = 2.0 / N
    nx = box(N)
    return {
        "name": f"poiseuille_N{N}",
        "grid": {"nx": nx, "ny": nx, "nz": 4, "h": h, "hz": h},
        "geometry": {"tube": {"radius": 1.0}},
        "fluid": {"nu": 1.0},
        "forcing": {"fz": 4.0},  # w = 1 - r^2, U_b = 0.5
        "sgs": {"model": "none"},
        "scalars": [{"name": "theta", "kappa": 1.0, "wall": {"type": "dirichlet", "value": 0.0}, "source": [0.0, -1.0]}],
        "init": {"type": "poiseuille", "bulk": 0.5},
        "time": {"tEnd": 1.5, "diagEvery": 5000, "stepsPerSubmit": 100},
        "output": {"mac": True},
    }


def analyse_poiseuille(run) -> dict:
    f = run.fields
    X, Y = np.meshgrid(run.x.astype(float), run.y.astype(float))
    r2 = X * X + Y * Y
    k = 1
    m = (f["state/mask"][k] & MASK_W) > 0
    w = f["state/w_face"][k].astype(float)
    exact = 1.0 - r2
    err = (w - exact)[m]
    h = run.config["grid"]["h"]
    Q = w[m].sum() * h * h
    # Nu from the scalar: theta_b = sum(w theta) / sum(w) over cells with a fluid centre.
    c = (f["state/mask"][k] & MASK_CENTRE) > 0
    th = f["state/theta"][k].astype(float)
    wc = f["state/w"][k].astype(float)
    theta_b = (wc * th)[c].sum() / wc[c].sum()
    Ub = Q / math.pi
    nu = Ub * 1.0 / (1.0 * -theta_b)  # Nu = G U_b R^2 / (kappa (-theta_b)), G = kappa = R = 1
    # The scalar's own discrete error against the exact fully developed profile for w = 1 - r^2:
    #   kappa lap(theta) = w  ->  theta = (r^2/4 - r^4/16) - 3/16
    th_exact = (r2 / 4 - r2 * r2 / 16) - 3.0 / 16.0
    terr = (th - th_exact)[c]
    return {
        "N": int(round(2.0 / h)),
        "w_rel_L2": float(np.sqrt(np.mean(err ** 2))),
        "w_rel_Linf": float(np.abs(err).max()),
        "Q_rel": float(Q / (math.pi / 2) - 1),
        "theta_rel_L2": float(np.sqrt(np.mean(terr ** 2)) / (3.0 / 16.0)),
        "Nu": float(nu),
        "Nu_rel": float(nu / NU_UHF - 1),
        "msPerStep": run.outputs["msPerStep"],
    }


def swirl_config(N: int) -> dict:
    h = 2.0 / N
    nx = box(N)
    return {
        "name": f"swirl_N{N}",
        "grid": {"nx": nx, "ny": nx, "nz": 4, "h": h, "hz": h},
        "geometry": {"tube": {"radius": 1.0}},
        "fluid": {"nu": 1.0},
        "sgs": {"model": "none"},
        "init": {"type": "swirl", "amplitude": 1.0},
        "time": {"tEnd": 0.08, "diagEvery": 40, "stepsPerSubmit": 40},
        "output": {"fields": False},
    }


def analyse_swirl(run) -> dict:
    s = run.outputs["series"]
    t = np.array(s["t"], float)
    ke = np.array(s["kineticEnergy"], float)
    sel = (t >= 0.01) & (ke > 0)
    slope = np.polyfit(t[sel], np.log(ke[sel]), 1)[0]
    exact = -2 * J11 ** 2
    return {
        "N": int(round(2.0 / run.config["grid"]["h"])),
        "decay": float(slope),
        "decay_exact": exact,
        "decay_rel": float(slope / exact - 1),
        "maxDivergence": run.outputs["maxDivergence"],
    }


# ------------------------------------------------------------------------------------------ turbulent
RE_TAU = 180.0


def pipe_config(N: int, sgs: str = "wale", t_end: float = 20.0, stats_start: float = 6.0) -> dict:
    """Re_tau = 180 in units R = u_tau = 1: nu = 1/180, -dP/dz/rho = 2 u_tau^2 / R."""
    h = 2.0 / N
    hz = 2 * h
    nx = box(N, pad=4, multiple=16)
    lz = 12.0
    nz = int(round(lz / hz))
    nz += nz % 2
    return {
        "name": f"pipe180_N{N}_{sgs}",
        "grid": {"nx": nx, "ny": nx, "nz": nz, "h": h, "hz": hz},
        "geometry": {"tube": {"radius": 1.0}},
        "fluid": {"nu": 1.0 / RE_TAU},
        "forcing": {"fz": 2.0},
        "sgs": {"model": sgs},
        "init": {"type": "turbulent", "bulk": 14.7, "amplitude": 0.3, "seed": 3},
        "time": {"tEnd": t_end, "cfl": 0.8, "statsStart": stats_start, "statsEvery": 10, "diagEvery": 200, "stepsPerSubmit": 20},
        "poisson": {"maxIter": 40, "tol": 1e-5, "preSmooth": 2},
        "output": {"fields": True},
    }


def load_dns() -> dict:
    rows = [list(map(float, l.split())) for l in DNS_FILE.read_text().splitlines() if l.strip() and not l.startswith("%") and not l.startswith("Re_tau") and not l.startswith("u_tau")]
    a = np.array(rows)
    order = np.argsort(a[:, 1])
    a = a[order]
    hdr = DNS_FILE.read_text()
    re_tau = float(hdr.split("Re_tau =")[1].split()[0])
    ut_ub = float(hdr.split("u_tau/U_b =")[1].split()[0])
    return {"yplus": a[:, 1], "U": a[:, 2], "urr": a[:, 4], "utt": a[:, 5], "uzz": a[:, 6], "uzur": a[:, 7], "re_tau": re_tau, "Ub_plus": 1.0 / ut_ub}


def analyse_pipe(run) -> dict:
    p = radial_profiles(run)
    dns = load_dns()
    r = p["r"]
    yp = (1.0 - r) * RE_TAU
    U = p["W"]
    ok = np.isfinite(U)
    Ub = run.outputs["bulk"]
    # Bulk from the time-averaged profile (the instantaneous one fluctuates): 2 int U r dr / R^2.
    rr = np.concatenate([[0.0], r[ok], [1.0]])
    UU = np.concatenate([[U[ok][0]], U[ok], [0.0]])
    Ub_mean = float(2 * np.trapezoid(UU * rr, rr))
    dU = np.interp(yp[ok], dns["yplus"], dns["U"])
    # Compare over the resolved part of the profile (y+ >= one cell, where the column statistics
    # are not mixed with the solid).
    h_plus = run.config["grid"]["h"] * RE_TAU
    band = ok & (yp >= h_plus)
    res = {
        "N": int(round(2.0 / run.config["grid"]["h"])),
        "sgs": run.config["sgs"]["model"],
        "cells": run.outputs["cells"],
        "h_plus": h_plus,
        "hz_plus": run.config["grid"]["hz"] * RE_TAU,
        "Ub_plus": Ub_mean,
        "Ub_plus_dns": dns["Ub_plus"],
        "Ub_rel": Ub_mean / dns["Ub_plus"] - 1,
        "Re_b": 2 * Ub_mean * RE_TAU,
        "friction_factor": 8 / Ub_mean ** 2,
        "friction_factor_dns": 8 / dns["Ub_plus"] ** 2,
        "friction_factor_blasius": 0.3164 * (2 * Ub_mean * RE_TAU) ** -0.25,
        "Uc_plus": float(U[ok][0]),
        "Uc_plus_dns": float(dns["U"][-1]),
        "U_max_abs_err": float(np.max(np.abs(U[band] - np.interp(yp[band], dns["yplus"], dns["U"])))),
        "U_rms_err": float(np.sqrt(np.mean((U[ok] - dU) ** 2))),
        "uzz_peak": float(np.nanmax(np.sqrt(np.maximum(p["uzuz"], 0)))),
        "uzz_peak_dns": float(dns["uzz"].max()),
        "urr_peak": float(np.nanmax(np.sqrt(np.maximum(p["urur"], 0)))),
        "urr_peak_dns": float(dns["urr"].max()),
        "utt_peak": float(np.nanmax(np.sqrt(np.maximum(p["utut"], 0)))),
        "utt_peak_dns": float(dns["utt"].max()),
        "uzur_peak": float(np.nanmax(p["uzur"])),
        "uzur_peak_dns": float(np.max(np.abs(dns["uzur"]))),
        "statsSamples": run.outputs["statsSamples"],
        "t_end_R_over_utau": run.outputs["t"],
        "msPerStep": run.outputs["msPerStep"],
        "msPerStepPerMcell": run.outputs["msPerStepPerMcell"],
        "gpuSecondsPerFlowThrough": run.outputs["gpuSecondsPerFlowThrough"],
        "gpuMiB": run.outputs["gpuBytes"] / 2 ** 20,
        "runSeconds": run.outputs["runSeconds"],
        "steps": run.outputs["steps"],
        "status": run.outputs["status"],
        "profile": {"yplus": yp[ok].tolist(), "U": U[ok].tolist(), "urr": np.sqrt(np.maximum(p["urur"][ok], 0)).tolist(),
                    "utt": np.sqrt(np.maximum(p["utut"][ok], 0)).tolist(), "uzz": np.sqrt(np.maximum(p["uzuz"][ok], 0)).tolist(),
                    "uzur": p["uzur"][ok].tolist()},
    }
    return res


def sst_reference(nr: int = 96) -> dict:
    """The axisymmetric k-omega SST (spray_sst.developed_pipe_sst) at the DNS bulk Reynolds number."""
    from stonelab.spray_cfd import graded_radial_faces
    from stonelab.spray_sst import developed_pipe_sst

    dns = load_dns()
    Ub = dns["Ub_plus"] * dns["re_tau"] / RE_TAU      # same Re_b = 2 U_b+ Re_tau as the DNS, nu = 1/180
    rf = graded_radial_faces(1.0, nr, 1e-3, 1.1)
    rc = 0.5 * (rf[1:] + rf[:-1])
    u, nut, k, om, tau, f = developed_pipe_sst(1.0, Ub, rc, rf, 1.0, 1.0 / RE_TAU)
    return {"nr": nr, "Re_b": 2 * Ub * RE_TAU, "f": float(f), "Ub_plus": float(Ub / np.sqrt(tau))}


# ------------------------------------------------------------------------------------------- driver
def get_run(cfg: dict, gpu: str):
    out = RUNS / cfg["name"]
    if (out / "outputs.json").exists():
        prev = json.loads((out / "input.json").read_text()) if (out / "input.json").exists() else None
        if prev == cfg:
            return load_run(out)
    t0 = time.time()
    print(f"running {cfg['name']} ...", flush=True)
    run = run_solver3d(cfg, out, gpu=gpu)
    print(f"  {cfg['name']}: {time.time() - t0:.0f} s ({run.outputs['status']})", flush=True)
    return run


def order(errs: list[float], Ns: list[int]) -> list[float]:
    return [math.log(errs[i] / errs[i + 1]) / math.log(Ns[i + 1] / Ns[i]) for i in range(len(errs) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="poiseuille,swirl,pipe180")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--pipe-n", default="48,64,128")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    path = HERE / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    cases = a.cases.split(",")
    if not a.report:
        if "poiseuille" in cases:
            Ns = [16, 32, 64]
            rows = [analyse_poiseuille(get_run(poiseuille_config(N), a.gpu)) for N in Ns]
            results["poiseuille"] = {
                "rows": rows,
                "order_w_L2": order([r["w_rel_L2"] for r in rows], Ns),
                "order_theta_L2": order([r["theta_rel_L2"] for r in rows], Ns),
                "order_Nu": order([abs(r["Nu_rel"]) for r in rows], Ns),
            }
        if "swirl" in cases:
            Ns = [16, 32, 64]
            rows = [analyse_swirl(get_run(swirl_config(N), a.gpu)) for N in Ns]
            results["swirl"] = {"rows": rows, "order": order([abs(r["decay_rel"]) for r in rows], Ns)}
        if "pipe180" in cases or "sst" in cases:
            results["sst_axisym"] = sst_reference()
        if "pipe180" in cases:
            rows = results.get("pipe180", {}).get("rows", [])
            for N in [int(n) for n in a.pipe_n.split(",")]:
                row = analyse_pipe(get_run(pipe_config(N), a.gpu))
                rows = [r for r in rows if not (r["N"] == N and r["sgs"] == row["sgs"])] + [row]
                results["pipe180"] = {"rows": sorted(rows, key=lambda r: (r["N"], r["sgs"]))}
                path.write_text(json.dumps(results, indent=1))
        path.write_text(json.dumps(results, indent=1))
    report(results)


def report(results: dict) -> None:
    from report import write_report  # noqa: E402  (local module)

    write_report(results, HERE)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
