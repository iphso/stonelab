"""Charged-mist gate (b): the GPU charging (solver3d chargedMist.ts) against analytic charging in a uniform field and
ion density, motion frozen.
  field only:     Pauthenier q = q_s t / (t + tau), tau = 4 eps0 / (n e mu)
  diffusion only: White q = (4 pi eps0 a k T / e^2) e ln(1 + pi a c_bar n e^2 t / (4 pi eps0 k T))
  both:           the reference's combined rate (ehd_particles.charging_rate) integrated by an implicit
                  ODE solver (the kernel splits it: exact Pauthenier, then exact White, per step)
    python3 validation/solver3d_mist/gate_charging.py [--gpu 1]
Writes gate_charging.json."""
import argparse
import json

import numpy as np
from scipy.integrate import solve_ivp

from common import HERE, run_case
from stonelab.ehd import E_CHARGE, EPS0, K_BOLTZMANN
from stonelab.ehd_particles import ION_MASS, charging_rate, pauthenier_saturation

RADII = [1e-6, 2.5e-6, 5e-6, 1e-5]
TIMES = [1e-4, 1e-3, 5e-3, 2e-2, 1e-1]
E, N, MU, T = 5e5, 1e14, 2e-4, 293.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="1")
    a = ap.parse_args()
    base = {"R": 0.075, "U": 2.0, "z0": 0.0, "z1": 1.0, "mobility": MU, "polarity": 1, "inlet": {"radii": RADII, "perClass": 2, "fixedRadius": 0.03},
            "frozen": True, "times": TIMES}
    tau = 4 * EPS0 / (N * E_CHARGE * MU)
    cbar = np.sqrt(8 * K_BOLTZMANN * T / (np.pi * ION_MASS))
    lB = E_CHARGE ** 2 / (4 * np.pi * EPS0 * K_BOLTZMANN * T)
    out = {"E": E, "n": N, "mobility": MU, "tau": tau, "cases": {}}
    worst = {}
    for mode, ch, fld in (("field", {"field": True, "diffusion": False}, {"kind": "uniform", "Er": E, "n": N}),
                          ("diffusion", {"field": False, "diffusion": True}, {"kind": "uniform", "Er": 0.0, "n": N}),
                          ("both", {"field": True, "diffusion": True}, {"kind": "uniform", "Er": E, "n": N})):
        for dt in (1e-5, 1e-4):
            res = run_case(f"gate_b_{mode}_dt{dt:g}", dict(base, field=fld, charging=ch, dtMax=dt), gpu=a.gpu)
            rows = []
            for r in res["results"]:
                t = r["t"]
                q = np.array(r["qAll"])
                aa = np.array(r["aAll"])
                for ra in RADII:
                    qg = float(np.mean(q[np.isclose(aa, ra, rtol=1e-5)]))
                    if mode == "field":
                        ref = pauthenier_saturation(ra, E) * t / (t + tau)
                    elif mode == "diffusion":
                        ref = E_CHARGE * (ra / lB) * np.log1p(np.pi * ra * cbar * N * lB * t)
                    else:
                        sol = solve_ivp(lambda _t, y: charging_rate(ra, y, E, N, MU, 1), (0, t), [0.0], method="LSODA",
                                        rtol=1e-10, atol=1e-30)
                        ref = float(sol.y[0, -1])
                    rows.append({"t": t, "a": ra, "q": qg, "q_ref": ref, "err": qg / ref - 1})
            e = max(abs(x["err"]) for x in rows)
            worst[f"{mode}_dt{dt:g}"] = e
            out["cases"][f"{mode}_dt{dt:g}"] = rows
            print(f"{mode:9s} dt {dt:g}: max |err| {e:.2e}")
            for x in rows:
                if abs(x["err"]) > 2e-3:
                    print(f"    t {x['t']:g} a {x['a'] * 1e6:g} um: q {x['q']:.4e} ref {x['q_ref']:.4e} ({x['err']:+.3%})")
    out["worst"] = worst
    (HERE / "gate_charging.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
