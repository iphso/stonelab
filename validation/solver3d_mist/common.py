"""Charged-mist gate helpers: write a case JSON for packages/physics/scripts/solver3d-mist.ts, run it on a GPU,
read the result. Cases, logs and outputs live under $SOLVER3D_MIST_RUNS (default ~/runs/solver3d/mist), never /tmp."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
RUNS = Path(os.environ.get("SOLVER3D_MIST_RUNS", Path.home() / "runs" / "solver3d" / "mist"))


def physics_dir() -> Path:
    return Path(os.environ.get("SOLVER3D_PHYSICS", REPO / "packages" / "physics"))


def write_table(path: Path, a: np.ndarray, b: np.ndarray, c: np.ndarray | None = None, d: np.ndarray | None = None) -> None:
    """(nr, nz) arrays -> vec4 f32 per entry, index i + nr j."""
    nr, nz = a.shape
    out = np.zeros((nz, nr, 4), np.float32)
    for k, arr in enumerate((a, b, c, d)):
        if arr is not None:
            out[:, :, k] = np.asarray(arr).T
    path.parent.mkdir(parents=True, exist_ok=True)
    out.tofile(path)


def run_case(name: str, case: dict, gpu: str = "1", timeout: float = 3 * 3600, reuse: bool = True) -> dict:
    cdir = RUNS / "cases"
    cdir.mkdir(parents=True, exist_ok=True)
    out = RUNS / "out" / f"{name}.json"
    case = dict(case, out=str(out))
    cpath = cdir / f"{name}.json"
    if reuse and out.exists() and cpath.exists() and json.loads(cpath.read_text()) == case:
        return json.loads(out.read_text())
    cpath.write_text(json.dumps(case))
    log = RUNS / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.run(["npx", "vite-node", "scripts/solver3d-mist.ts", "--", str(cpath), gpu], cwd=physics_dir(),
                           stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"case {name} failed (rc {p.returncode}); see {log}")
    print(f"  {name}: {time.time() - t0:.0f} s", flush=True)
    return json.loads(out.read_text())
