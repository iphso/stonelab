"""Charged-mist gates (a) and (d) on the GPU charged-mist tracker (solver3d chargedMist.ts), 1/7-power pipe flow with the
van Driest eddy diffusivity, no electrodes.
(a) Deutsch-Anderson: drops at a fixed charge (no ions) in a uniform radial field, strong mixing
    (w R / D_t << 1): collected = 1 - exp(-2 w L / (R U)), as tests/test_ehd_particles.py.
(d) Little's law / well-mixed: no field, a reflecting wall: a well-mixed (flux-weighted) inlet must stay
    uniform (time-integrated radial occupancy / annulus volume = the inlet concentration) and the mean
    residence time must be V / Q = L / U; with deposition on, in = out + deposited.
    python3 validation/solver3d_mist/gate_mixing.py [--gpu 1]
Writes gate_mixing.json."""
import argparse
import json

import numpy as np

from common import HERE, run_case
from stonelab.ehd_particles import MU_AIR, PipeFlow, cunningham


def python_deutsch(R, L, U, E, q0, ra, n=20000):
    """The axisymmetric reference tracker (ehd_particles.track_period_reference) on the same case."""
    from types import SimpleNamespace
    from stonelab.ehd import AxiElectrostatics, AxiGrid, graded_faces
    from stonelab.ehd_particles import Parcels, track_period_reference
    g = AxiGrid(graded_faces(0.0, R, [], 1e-3, 2.5e-3), np.linspace(0.0, L, 21), periodic_z=True)
    es = AxiElectrostatics(g, [])
    zero = np.zeros((g.nr, g.nz))
    sol = SimpleNamespace(E_r=np.full_like(zero, E), E_z=zero, rho_ion=zero)
    rng = np.random.default_rng(1)
    flow = PipeFlow(U=U, R=R)
    p = Parcels.uniform_inlet([ra], [1.0], n, flow, rng, q0=[q0])
    return float(track_period_reference(es, sol, p, flow, 2e-4, +1, rng, n_classes=1, settle=False).wall_number[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--n", type=int, default=40000)
    a = ap.parse_args()
    out = {"deutsch": [], "mixing": []}
    # (a) Deutsch-Anderson
    for R, L, U, E, q0 in ((0.05, 2.0, 2.0, 2e5, 4.1e-17), (0.075, 2.0, 2.0, 2e5, 4.1e-17), (0.05, 2.0, 2.0, 2e5, 1.0e-16),
                           (0.075, 0.35, 2.0, 5e5, 1.6e-16)):
        ra = 5e-6
        w = q0 * E * cunningham(ra) / (6 * np.pi * MU_AIR * ra)
        flow = PipeFlow(U=U, R=R)
        case = {"R": R, "U": U, "z0": 0.0, "z1": L, "mobility": 2e-4, "polarity": 1, "gravityZ": 0,
                "field": {"kind": "uniform", "Er": E, "n": 0.0}, "inlet": {"radii": [ra], "perClass": a.n, "q0": [q0]},
                "seed": 7}
        res = run_case(f"gate_a_R{R}_L{L}_E{E:g}_q{q0:g}", case, gpu=a.gpu)
        c = res["results"][0]["classes"][0]
        da = 1 - np.exp(-2 * w * L / (R * U))
        mix = w * R / float(flow.D_t(R / 2))
        se = np.sqrt(c["wall"] * (1 - c["wall"]) / a.n)
        row = {"R": R, "L": L, "U": U, "E": E, "q0": q0, "w": w, "wR_over_Dt": mix, "collected": c["wall"], "deutsch": da,
               "diff": c["wall"] - da, "stat_err": se, "closure": c["closure"]}
        if R == 0.05:
            row["python_reference"] = python_deutsch(R, L, U, E, q0, ra)
        out["deutsch"].append(row)
        print(f"(a) R {R} L {L} w {w:.3f} m/s (w R/D_t {mix:.2f}): collected {c['wall']:.4f} vs Deutsch {da:.4f}"
              f" ({c['wall'] - da:+.4f}, stat +-{se:.4f}); closure {c['closure']:.1e}"
              + (f"; python reference {row['python_reference']:.4f}" if "python_reference" in row else ""))
    # (d) Little's law and the well-mixed condition
    nb = 20
    for R, L, U, disp in ((0.075, 0.35, 2.0, True), (0.075, 0.35, 2.0, False), (0.05, 2.0, 2.0, True)):
        case = {"R": R, "U": U, "z0": 0.0, "z1": L, "mobility": 2e-4, "polarity": 1, "gravityZ": 0,
                "field": {"kind": "uniform", "Er": 0.0, "n": 0.0}, "inlet": {"radii": [5e-6], "perClass": a.n},
                "reflectWall": True, "noDispersion": not disp, "radialBins": nb, "seed": 11}
        res = run_case(f"gate_d_R{R}_L{L}_disp{int(disp)}", case, gpu=a.gpu)
        r0 = res["results"][0]
        c = r0["classes"][0]
        occ = np.array(r0["bins"][0])           # integral of w dt per annulus, number flow 1 in total
        edges = np.linspace(0, R, nb + 1)
        vol = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2) * L
        Q = U * np.pi * R ** 2
        conc = occ / vol / (1.0 / Q)            # relative to the inlet mixing-cup concentration
        W, W_ref = c["holdUpPerFlow"], L / U
        row = {"R": R, "L": L, "dispersion": disp, "mean_residence": W, "V_over_Q": W_ref, "little_err": W / W_ref - 1,
               "conc_profile": conc.tolist(), "conc_rms_dev": float(np.sqrt(np.mean((conc - 1) ** 2))),
               "conc_inner_half": float(np.average(conc[: nb // 2], weights=vol[: nb // 2])),
               "conc_outer_half": float(np.average(conc[nb // 2:], weights=vol[nb // 2:])),
               "escaped": c["escaped"], "closure": c["closure"], "stalled": c["stalled"]}
        out["mixing"].append(row)
        print(f"(d) R {R} L {L} dispersion {disp}: mean residence {W:.4f} s vs V/Q {W_ref:.4f} ({row['little_err']:+.2%});"
              f" occupancy/inlet conc: rms dev {row['conc_rms_dev']:.3f}, inner half {row['conc_inner_half']:.3f},"
              f" outer half {row['conc_outer_half']:.3f}; outer bins {np.round(conc[-4:], 3).tolist()}; escaped {c['escaped']:.4f}")
    # deposition on: closure
    case = {"R": 0.075, "U": 2.0, "z0": 0.0, "z1": 0.35, "mobility": 2e-4, "polarity": 1, "gravityZ": -1,
            "field": {"kind": "uniform", "Er": 3e5, "n": 1e14}, "inlet": {"radii": [1e-6, 2.5e-6, 5e-6, 1e-5], "perClass": a.n // 4},
            "seed": 13}
    res = run_case("gate_d_closure", case, gpu=a.gpu)
    out["closure"] = [{k: c[k] for k in ("d_um", "escaped", "wall", "plate", "stalled", "closure")} for c in res["results"][0]["classes"]]
    for c in out["closure"]:
        print(f"(d) closure d {c['d_um']:.0f} um: escaped {c['escaped']:.4f} + wall {c['wall']:.4f} + plate {c['plate']:.4f}"
              f" + in flight {c['stalled']:.4f} - 1 = {c['closure']:.1e}")
    (HERE / "gate_mixing.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
