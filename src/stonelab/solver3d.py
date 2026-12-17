"""Launch StoneLab's 3D WebGPU gas solver (packages/physics/src/solver3d) from Python.

The solver itself is WGSL driven by TypeScript; on this side we only write its JSON config, run
the Node runner (Dawn) as a subprocess and read the run directory back:

    <run>/config.json   resolved config (+ git sha, GPU)
    <run>/outputs.json  scalar outputs, timings, memory, diagnostics series
    <run>/fields.npz    numpy arrays in the run-store convention (docs/runstore.md):
                        grid/cart/{x,y,z} cell centres and {xf,yf,zf} lower faces;
                        state/{u,v,w,nut,phi,mask,<scalar>} shape (nz, ny, nx) on the centres
                        (state/{u,v,w}_face on the faces, with output.mac); stats/<slot> column
                        statistics (z- and time-averaged), shape (ny, nx) on grid/plane/{x,y};
                        outputs.json["fieldManifest"] gives each field's grid and location
    <run>/log.txt       the runner's log

See docs/solver3d.md for the method and the output layout.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import runstore

REPO = Path(__file__).resolve().parents[2]
PHYSICS = REPO / "packages" / "physics"


def physics_dir() -> Path:
    """The TypeScript package a run uses: $SOLVER3D_PHYSICS (a frozen snapshot, see `snapshot`) or the
    working tree's packages/physics."""
    return Path(os.environ.get("SOLVER3D_PHYSICS", PHYSICS))


def snapshot(tag: str | None = None) -> Path:
    """Freezes the solver's TypeScript (src, scripts, package.json) under <repo>/.snap/<tag>/physics and
    points $SOLVER3D_PHYSICS at it, so a long batch keeps running the code it started with while the
    working tree changes (node resolution still finds <repo>/node_modules)."""
    import shutil
    import time as _time

    tag = tag or _time.strftime("%Y%m%d-%H%M%S")
    dst = REPO / ".snap" / tag / "physics"
    if not dst.exists():
        dst.mkdir(parents=True)
        for item in ("src", "scripts"):
            shutil.copytree(PHYSICS / item, dst / item)
        for item in ("package.json", "tsconfig.json"):
            shutil.copy2(PHYSICS / item, dst / item)
    os.environ["SOLVER3D_PHYSICS"] = str(dst)
    return dst

# Mask bits (packages/physics/src/solver3d/geometry.ts MASK).
MASK_UNKNOWN, MASK_U, MASK_V, MASK_W, MASK_CENTRE = 1, 2, 4, 8, 16


@dataclass
class Solver3DRun:
    path: Path
    config: dict[str, Any]
    outputs: dict[str, Any]
    fields: dict[str, np.ndarray]

    @property
    def x(self) -> np.ndarray:
        return self.fields["grid/cart/x"]

    @property
    def y(self) -> np.ndarray:
        return self.fields["grid/cart/y"]

    @property
    def z(self) -> np.ndarray:
        return self.fields["grid/cart/z"]


@runstore.hook("solver3d")
def run_solver3d(config: dict[str, Any], out_dir: str | os.PathLike, gpu: str | int = "auto",
                 timeout: float | None = None, quiet: bool = True,
                 plugins: list[str | os.PathLike] | None = None) -> Solver3DRun:
    """Runs one Solver3D case to completion and loads it. Raises on a failed run.

    `plugins`: TypeScript modules the runner imports before building the run (the runner's --plugin),
    e.g. one that registers the body kinds named in config["geometry"]["bodies"]
    (packages/physics/src/solver3d/bodies.ts).

    Recorded in the run store (solver "solver3d") when recording is on: STONELAB_RECORD=1, or inside
    `runstore.recording(design_id=..., group=...)` -- which is how a 3-D run joins its axisymmetric
    counterpart of the same design."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "input.json"
    cfg_path.write_text(json.dumps(config, indent=1))
    phys = physics_dir()
    cmd = ["npx", "vite-node", str(phys / "scripts" / "solver3d-run.ts"), "--", str(cfg_path), str(out), f"--gpu={gpu}"]
    if plugins:
        cmd.append("--plugin=" + ",".join(str(Path(p).resolve()) for p in plugins))
    proc = subprocess.run(cmd, cwd=phys, capture_output=quiet, text=True, timeout=timeout)
    if proc.returncode not in (0,):
        tail = (proc.stdout or "")[-2000:] + (proc.stderr or "")[-2000:] if quiet else ""
        raise RuntimeError(f"solver3d run failed (exit {proc.returncode}) in {out}\n{tail}")
    return load_run(out)


def load_run(out_dir: str | os.PathLike) -> Solver3DRun:
    out = Path(out_dir)
    config = json.loads((out / "config.json").read_text())
    outputs = json.loads((out / "outputs.json").read_text())
    fields: dict[str, np.ndarray] = {}
    if (out / "fields.npz").exists():
        with np.load(out / "fields.npz") as z:
            fields = {_LEGACY.get(k, _legacy(k)): z[k] for k in z.files}
    return Solver3DRun(out, config, outputs, fields)


# Runs written before the run-store naming (flat keys) load under the current names.
_LEGACY = {"x": "grid/cart/x", "y": "grid/cart/y", "z": "grid/cart/z", "u": "state/u", "v": "state/v",
           "w": "state/w", "nut": "state/nut", "phi": "state/phi", "mask": "state/mask",
           "u_face": "state/u_face", "v_face": "state/v_face", "w_face": "state/w_face"}


def _legacy(k: str) -> str:
    if k.startswith("scalar_"):
        return "state/" + k[7:]
    if k.startswith("stat_"):
        return "stats/" + k[5:]
    return k


def radial_profiles(run: Solver3DRun, nbins: int | None = None) -> dict[str, np.ndarray]:
    """Bins the column statistics (stat_*) of a tube run by radius: means and the radial/azimuthal/
    axial moments. Returns r (bin centres) and per-bin averages; empty bins are NaN."""
    f = run.fields
    R = run.config["geometry"]["tube"]["radius"]
    X, Y = np.meshgrid(run.x.astype(float), run.y.astype(float))
    r = np.hypot(X, Y)
    h = run.config["grid"]["h"]
    nb = nbins or int(round(R / (0.5 * h)))
    edges = np.linspace(0, R, nb + 1)
    idx = np.digitize(r, edges) - 1
    inside = (idx >= 0) & (idx < nb)
    c, s = np.where(r > 0, X / np.maximum(r, 1e-300), 1), np.where(r > 0, Y / np.maximum(r, 1e-300), 0)
    st = {k[6:]: f[k].astype(float) for k in f if k.startswith("stats/")}
    U, V, W = st["u"], st["v"], st["w"]
    uu = st["uu"] - U * U
    vv = st["vv"] - V * V
    ww = st["ww"] - W * W
    uv = st["uv"] - U * V
    uw = st["uw"] - U * W
    vw = st["vw"] - V * W
    q = {
        "W": W,
        "Ur": U * c + V * s,
        "Ut": -U * s + V * c,
        "urur": c * c * uu + 2 * c * s * uv + s * s * vv,
        "utut": s * s * uu - 2 * c * s * uv + c * c * vv,
        "uzuz": ww,
        "uzur": c * uw + s * vw,
        "S0": st.get("s0", np.zeros_like(W)),
        "WS0": st.get("ws0", np.zeros_like(W)),
    }
    out = {"r": 0.5 * (edges[1:] + edges[:-1])}
    for k, a in q.items():
        num = np.bincount(idx[inside], weights=a[inside], minlength=nb)
        cnt = np.bincount(idx[inside], minlength=nb)
        out[k] = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    out["count"] = np.bincount(idx[inside], minlength=nb)
    return out


def record_run(out_dir: str | os.PathLike, design_id: str | None = None, tags: list[str] | None = None, group: str | None = None) -> str:
    """Records an existing run directory in the run store (for runs launched outside run_solver3d, e.g.
    straight through the Node runner): the same record the solver3d hook writes. Returns the run id."""
    run = load_run(out_dir)
    ad = runstore._ADAPTERS["solver3d"]
    cfg_in = json.loads((Path(out_dir) / "input.json").read_text()) if (Path(out_dir) / "input.json").exists() else run.config
    pre = ad.pre((cfg_in,), {})
    post = ad.post((cfg_in,), {}, run, pre)
    return runstore.record("solver3d", pre["config"], post["outputs"], fields=post["fields"], traces=post["traces"],
                           design_id=design_id, status=post["status"], tags=tags, grids=pre.get("grids"), group=group,
                           manifest=post.get("manifest"))
