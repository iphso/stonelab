"""Benchmarks for the 3D two-fluid solver (stonelab.twofluid3d).

  python -m stonelab.benchmarks.twofluid3d dambreak [cells_per_a ...]
      Collapse of a square water column (a = 2.25 in) in air, against Martin & Moyce (1952),
      "An experimental study of the collapse of liquid columns on a rigid horizontal plane",
      Phil. Trans. R. Soc. A 244:312-324, Table 1 (n^2 = 1, mean column). Front Z = x/a
      (99.9th percentile of particle x) against T = t sqrt(g/a). The authors shifted their
      time origin so that T = 0.80 at Z = 1.44; both raw and aligned errors are reported.
      Measured (2026-12-03, float32): T(Z = 4.56) = 3.60 / 3.07 / 2.90 at 10 / 16 / 24 cells
      per a, against 3.04 measured; aligned RMS 0.27 / 0.046 / 0.029. At 24 cells the front
      runs ~5 % ahead of the experiment, as inviscid solvers do on this case.

  python -m stonelab.benchmarks.twofluid3d jet OUT.npz [n] [T] [psi_r]
      Pulsed round water jet (6 m/s +- 35 % at 12 Hz, 2 cm radius nozzle) into open air,
      grid 2n x 1.5n x 1.5n over 1.2 m. Saves particle snapshots every 20 ms for rendering
      (`render`). Qualitative: resolved caps spread into sheets that become dispersed spray.

  python -m stonelab.benchmarks.twofluid3d render IN.npz OUTPREFIX   (needs matplotlib, ffmpeg)
"""
from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import torch

from ..twofluid3d import Params3D, TwoFluid3D, nozzle

# Martin & Moyce (1952) Table 1, square column (n^2 = 1), a = 2.25 in, mean column: (Z, T)
MARTIN_MOYCE_SQUARE = np.array([
    (1.11, .43), (1.22, .62), (1.44, .80), (1.67, .97), (1.89, 1.14), (2.11, 1.29), (2.33, 1.45),
    (2.56, 1.62), (2.78, 1.76), (3.00, 1.93), (3.22, 2.07), (3.44, 2.24), (3.67, 2.40), (3.89, 2.54),
    (4.11, 2.71), (4.33, 2.87), (4.56, 3.04)])


def dambreak(k=16, device=None, dtype=torch.float32, T_end=3.6):
    """Run the square-column collapse with k cells per column width; returns a dict with the
    front history and the comparison against Martin & Moyce."""
    a, g = 2.25 * 0.0254, 9.81
    h = a / k
    nx, ny, nz = 6 * k, int(1.5 * k), max(4, k // 2)
    s = TwoFluid3D(nx, ny, nz, h, Params3D(open_sides="y+", dt_max=1e-3, rtol=1e-6), device=device, dtype=dtype)
    s.fill_box((0, 0, 0), (a, a, nz * h), per_cell=2)
    ts, zs = [], []
    while s.t * math.sqrt(g / a) < T_end:
        s.step()
        ts.append(s.t * math.sqrt(g / a))
        zs.append(float(torch.quantile(s.P.x[:, 0], 0.999)) / a)
    ts, zs = np.array(ts), np.array(zs)
    Z, T = MARTIN_MOYCE_SQUARE.T
    T_sim = np.interp(Z, zs, ts)
    shift = 0.80 - np.interp(1.44, zs, ts)
    sel = Z >= 1.44
    raw, al = T_sim - T, T_sim + shift - T
    return dict(k=k, t=ts, z=zs, Z=Z, T=T, T_sim=T_sim, shift=shift,
                max_raw=float(np.abs(raw[sel]).max()), rms_aligned=float(np.sqrt((al[sel] ** 2).mean())))


def jet(out, n=96, T=0.5, psi_r=1.0, device=None, Lx=1.2, radius=0.02, U0=6.0, freq=12.0, log=print):
    nx, ny, nz = 2 * n, (3 * n) // 2, (3 * n) // 2
    h = Lx / nx
    p = Params3D(open_sides="x+y-y+z-z+", psi_r=psi_r, dt_max=2e-3, rtol=1e-5, max_iter=100)
    s = TwoFluid3D(nx, ny, nz, h, p, device=device)
    s.emitters.append(nozzle((0.8 * ny * h, 0.5 * nz * h), radius,
                             lambda t: U0 * (1 + 0.35 * math.sin(2 * math.pi * freq * t)), per_cell=2))
    snaps, nxt = [], 0.0
    while s.t < T:
        s.step()
        if s.t >= nxt and len(s.P):
            nxt += 0.02
            P = s.P
            disp = s.dispersed if len(s.dispersed) == len(P) else torch.zeros(len(P), dtype=torch.bool, device=s.device)
            snaps.append(dict(t=s.t, x=P.x.cpu().numpy().astype(np.float32), v=P.v.cpu().numpy().astype(np.float16),
                              disp=disp.cpu().numpy()))
            log(f"t={s.t:.3f} N={len(P)} dispersed={float(disp.float().mean()) * 100:.1f}% "
                f"pcg={s.iters} air_max={s.ambient_speed():.1f} m/s")
    np.savez_compressed(out, h=h, shape=(nx, ny, nz), snaps=np.array(snaps, dtype=object))
    return s


def render(src, pre, ppm=600):
    import os
    import subprocess
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(src, allow_pickle=True)
    h, shape = float(d["h"]), tuple(d["shape"])
    ext = [n * h for n in shape]

    def view(x, disp, a, b, W, H):
        i = np.clip((x[:, a] * ppm).astype(int), 0, W - 1)
        j = np.clip(((ext[b] - x[:, b]) * ppm).astype(int), 0, H - 1)
        k = j * W + i
        res = np.bincount(k[~disp], minlength=W * H).reshape(H, W)
        spr = np.bincount(k[disp], minlength=W * H).reshape(H, W)
        img = np.ones((H, W, 3)) * np.array([0.05, 0.06, 0.09])
        for cnt, col, sc in ((res, (0.25, 0.55, 0.95), 6.0), (spr, (1.0, 0.65, 0.25), 1.5)):
            al = (1 - np.exp(-cnt / sc))[..., None]
            img = img * (1 - al) + np.array(col) * al
        return img

    os.makedirs(pre + "_frames", exist_ok=True)
    for n, s in enumerate(d["snaps"]):
        x, disp = s["x"], s["disp"].astype(bool)
        W, H, Hz = int(ext[0] * ppm), int(ext[1] * ppm), int(ext[2] * ppm)
        fig, ax = plt.subplots(2, 1, figsize=(W / 100, (H + Hz) / 100 + 0.6), dpi=100,
                               gridspec_kw=dict(height_ratios=[H, Hz]))
        for a_, im, lab in ((ax[0], view(x, disp, 0, 1, W, H), "side (x-y)"), (ax[1], view(x, disp, 0, 2, W, Hz), "top (x-z)")):
            a_.imshow(im, interpolation="nearest")
            a_.set_xticks([])
            a_.set_yticks([])
            a_.text(5, 15, lab, color="w", fontsize=8)
        ax[0].set_title(f"t = {s['t']:.2f} s   N = {len(x):,}   dispersed {disp.mean() * 100:.1f} %", fontsize=9)
        fig.tight_layout(pad=0.2)
        fig.savefig(f"{pre}_frames/{n:04d}.png", facecolor="k")
        plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", f"{pre}_frames/%04d.png",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", pre + ".mp4"], check=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    warnings.filterwarnings("ignore", message=".*SuperLU.*")
    cmd = argv[0] if argv else "dambreak"
    if cmd == "dambreak":
        for k in [int(x) for x in argv[1:]] or [16]:
            r = dambreak(k)
            print(f"k={k}: T(Z=4.56) = {r['T_sim'][-1]:.2f} (measured 3.04); max |dT| raw {r['max_raw']:.3f}, "
                  f"RMS aligned {r['rms_aligned']:.3f} (Z >= 1.44)")
    elif cmd == "jet":
        jet(argv[1], *(int(argv[2]),) if len(argv) > 2 else (),
            **({"T": float(argv[3])} if len(argv) > 3 else {}), **({"psi_r": float(argv[4])} if len(argv) > 4 else {}))
    elif cmd == "render":
        render(argv[1], argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
