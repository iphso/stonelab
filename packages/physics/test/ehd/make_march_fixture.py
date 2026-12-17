"""Python march_section at several seeds on a wire-in-tube section: the spread the TS march must land in.
    PYTHONPATH=../../src python3 test/ehd/make_march_fixture.py"""
import json, time
from pathlib import Path
import numpy as np
from stonelab.ehd_particles import WireTubeSection, march_section

radii = [1.5e-6, 3.75e-6, 7.5e-6]
lwc = 2e-3
conc = [(lwc / 3) / (998 * 4 / 3 * np.pi * a ** 3) for a in radii]
SEC = dict(R=0.05, wire_radius=5e-4, period=0.05, n_periods=3, voltage=-30e3, mobility=2.1e-4)
sec = WireTubeSection(**SEC)
runs = []
for seed in range(4):
    t = time.time()
    r = march_section(sec, -1, 2.0, radii, conc, n_per_class=1000, coupling_iters=2, seed=seed)
    runs.append(dict(collected=r.collected_frac.tolist(), emitter=r.emitter_frac.tolist(), escaped=r.escaped_frac.tolist(),
                     currents=r.current_per_period, no_mist=r.current_no_mist, seconds=time.time() - t))
    print(seed, np.round(r.collected_frac, 4), [round(c * 1e6, 3) for c in r.current_per_period], f"{time.time()-t:.1f}s")
Path(__file__).with_name("fixtures").joinpath("march_wiretube.json").write_text(
    json.dumps(dict(section=SEC, U=2.0, polarity=-1, radii=radii, conc=conc, runs=runs)))
