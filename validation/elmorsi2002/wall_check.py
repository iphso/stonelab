"""El-Morsi (2002): a 1-D wall-dominated bound -- what the duct's wetted wall alone can do to the air.

    python3 wall_check.py      -> wall_check.json (run.py --report tabulates it)

spray_cfd puts 97-99 % of the spray on the wall within ~0.3 m of the nozzle, so its prediction is
wall-film dominated. The horizontal rig cannot be represented by the axisymmetric gas (the gravity
vector now reaches the spray parcels in 3-D: CFDConfig.gravity, the 'horizontal' rows), so this check
asks the defensible 1-D question instead: an air stream in the 0.20 m duct exchanging with a water
film covering the ENTIRE 1.52 m spray chamber wall, the film held at the water INLET temperature
(the coldest it can be: an optimistic bound), Gnielinski Nu / Sh with the entry factor, Stefan
suction, evaporation or condensation (stonelab.wall_transfer, wet=True). If the bound falls far short
of the measured cooling, the rig is not wall-dominated: its transfer happened on drops in flight
(fine drops the photographs miss, splash/rebound off the wall and the screen), and no wall model --
vertical or horizontal -- can recover it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
import run as E  # noqa: E402
from stonelab import wall_transfer as WT  # noqa: E402


def main():
    prev = {(r["run"], r["preset"], r.get("tag")): r for r in json.loads((HERE / "results.json").read_text())}
    out = []
    for run in E.DATA["runs"]:
        ri = E.run_inputs(run)
        m = E.measured(run["id"])
        b = WT.tube_condenser_1d(2 * E.R, E.L_SPRAY, ri["U"], ri["T_in"], ri["RH_in"], 1e6, ri["T_w_in"],
                                 props="real", wet=True)
        # air-side duty (W) from the enthalpy change, as El-Morsi's Q_air
        dh = lambda T, w: E.h_air(ri["T_in"], ri["w_in"]) - E.h_air(T, w)
        cfd = prev.get((run["id"], "hifi", "baseline"), {})
        out.append(dict(run=run["id"], T_in=ri["T_in"], T_water_in=ri["T_w_in"], U=ri["U"],
                        T_out_meas=m["T_out"], w_out_meas=m["w_out"], Q_air_meas=ri["m_dry"] * dh(m["T_out"], m["w_out"]) * 1e3,
                        T_out_wall=b["T_out"], w_out_wall=b["w_out"], Q_air_wall=ri["m_dry"] * dh(b["T_out"], b["w_out"]) * 1e3,
                        T_out_cfd=cfd.get("T_out"), Q_air_cfd=cfd.get("Q_air_W")))
        r = out[-1]
        print(f"{r['run']}: T_out meas {r['T_out_meas']:.2f} / wall bound {r['T_out_wall']:.2f} / CFD {r['T_out_cfd']:.2f}; "
              f"Q_air meas {r['Q_air_meas']:.0f} / wall bound {r['Q_air_wall']:.0f} / CFD {r['Q_air_cfd']:.0f} W")
    (HERE / "wall_check.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
