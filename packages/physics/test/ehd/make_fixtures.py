"""Reference fixtures for the TS port (test/ehd/wiretube.test.ts), from the Python
reference stonelab.ehd / ehd_particles on wire-in-tube cells (WireTubeSection). Run with
the reference on the path:
    PYTHONPATH=../../src python3 test/ehd/make_fixtures.py
Writes fixtures/wiretube_<case>.json (scalars + grid) and .bin (float64 fields)."""
import json, time
from pathlib import Path
import numpy as np
from stonelab.ehd import solve_corona
from stonelab.ehd_particles import PipeFlow, WireTubeSection, flow_around_emitters

OUT = Path(__file__).parent / "fixtures"
CASES = {
    # generic coaxial precipitator cells, well above Peek onset (~17 kV and ~27 kV)
    "neg30": dict(R=0.05, wire_radius=5e-4, period=0.05, V=-30e3, U=2.0),
    "pos40": dict(R=0.08, wire_radius=1e-3, period=0.08, V=40e3, U=1.5),
}
for name, c in CASES.items():
    pol = 1 if c["V"] > 0 else -1
    mob = {1: 1.4e-4, -1: 2.1e-4}[pol]
    sec = WireTubeSection(R=c["R"], wire_radius=c["wire_radius"], period=c["period"], n_periods=1,
                          voltage=c["V"], mobility=mob)
    g, es = sec.build()
    flow = PipeFlow(U=c["U"], R=c["R"])
    ur, uz = flow_around_emitters(es, flow)
    t = time.time()
    sol = solve_corona(es, mob, pol, gas_velocity=(ur, uz))
    dt = time.time() - t
    meta = dict(case=c, nr=g.nr, nz=g.nz, mobility=mob, polarity=pol, seconds=dt, converged=bool(sol.converged),
                current_wall=sol.current_wall, current_emitted=sol.current_emitted, current_ends=sol.current_ends,
                surface_field_ratio=sol.surface_field_ratio.tolist(), n_cut=len(es.links.cp))
    (OUT / f"wiretube_{name}.json").write_text(json.dumps(meta))
    np.concatenate([sol.phi.ravel(), sol.rho_ion.ravel(), ur.ravel(), uz.ravel(), sol.E_r.ravel(), sol.E_z.ravel()]).astype("<f8").tofile(OUT / f"wiretube_{name}.bin")
    print(name, g.nr, g.nz, f"I={sol.current_wall*1e6:.3f} uA", f"{dt:.1f}s", sol.converged)
