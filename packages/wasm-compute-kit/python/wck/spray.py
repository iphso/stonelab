"""Spray parcels through a frozen spray-stage gas field (kernels/src/spray_trace.rs):
StoneLab's spray_cfd.SprayCFD.trace, compiled. Plain arrays in and out; the
StoneLab side maps its solver state.

Parcels run in particles.CHUNKS chunks (in parallel where backend().map can),
combined in chunk order: the result does not depend on the thread count."""
import numpy as np

from . import backend
from ._backend import In, InOut
from .particles import chunks

TOP, BOTTOM, WALL, HOVER, EVAPORATED = 1, 2, 3, 4, 5
ACC_KEYS = ("Sw", "Aw", "Sh", "Bh", "Fz", "Fr", "Cz", "Cr", "rhoq", "liq", "Au", "Bu", "Cap", "CapT", "out")
FATE_KEYS = ("top", "bottom", "wall", "hover", "evaporated", "top_E", "bottom_E", "wall_E", "hover_E", "evaporated_E")


def _f(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def spray_trace(rf, zf, hr, dzc, gas, er_face, parcels, *, R, Ls, L, dt_max, cfl, t_max, max_steps, n_cls, seed,
                drop_model=0):
    """gas: dict of (nr, nz) cell arrays T, w, rho_dry, u, v, D, dDdr, dDdz, urms; er_face
    (nr + 1, nz); parcels: dict x y z vx vy vz a T q wt m0 (float) and cls (int).
    Returns dict(acc: {key: ncell}, coll (3, n_cls * ncell), dep (2, nz), fates {key: float},
    top_cls, state, cross (6, n: r a q T v_r v_z at the last upward crossing of Ls), trans (from, to, value), steps).
    drop_model: 0 Ranz-Marshall lumped drop, 1 Abramzon-Sirignano film + finite liquid conductivity."""
    nr, nz = len(rf) - 1, len(zf) - 1
    nc = nr * nz
    g = np.concatenate([_f(gas[k]).ravel() for k in ("T", "w", "rho_dry", "u", "v", "D", "dDdr", "dDdz", "urms")])
    par = np.array([R, Ls, L, dt_max, cfl, t_max, max_steps, n_cls, drop_model], dtype=np.float64)
    keys = ("x", "y", "z", "vx", "vy", "vz", "a", "T", "q", "wt", "m0")
    n = len(parcels["x"])
    pk = np.stack([_f(parcels[k]) for k in keys]) if n else np.zeros((len(keys), 0))
    cls = np.ascontiguousarray(parcels["cls"], dtype=np.int32)
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    common = [nr, nz, In(_f(rf)), In(_f(zf)), In(_f(hr)), In(_f(dzc)), In(g), In(_f(er_face).ravel()), In(par),
              seed & 0xFFFFFFFF, seed >> 32]
    cap = 16 * nc
    while True:
        parts, argsets = [], []
        for p0, p1 in chunks(n):
            m = p1 - p0
            o = dict(acc=np.zeros(len(ACC_KEYS) * nc), coll=np.zeros(3 * n_cls * nc), dep=np.zeros(2 * nz),
                     fates=np.zeros(10), top=np.zeros(n_cls), state=np.zeros(m, np.int32), cross=np.zeros(6 * m),
                     tf=np.zeros(cap, np.uint32), tt=np.zeros(cap, np.uint32), tv=np.zeros(cap), steps=np.zeros(1, np.uint32))
            parts.append((p0, p1, o))
            argsets.append(common + [p0, m, In(np.ascontiguousarray(pk[:, p0:p1]).ravel()), In(cls[p0:p1]),
                                     InOut(o["acc"]), InOut(o["coll"]), InOut(o["dep"]), InOut(o["fates"]), InOut(o["top"]),
                                     InOut(o["state"]), InOut(o["cross"]), cap, InOut(o["tf"]), InOut(o["tt"]),
                                     InOut(o["tv"]), InOut(o["steps"])])
        counts = backend().map("wck_st_trace", argsets)
        if max(counts, default=0) <= cap:
            break
        cap = int(max(counts) * 1.25) + 16           # rare: run again with room for every transfer
    acc, coll, dep = np.zeros(len(ACC_KEYS) * nc), np.zeros(3 * n_cls * nc), np.zeros(2 * nz)
    fates, top = np.zeros(10), np.zeros(n_cls)
    state, cross = np.zeros(n, np.int32), np.zeros((6, n))
    tf, tt, tv = [], [], []
    steps = 0
    for (p0, p1, o), cnt in zip(parts, counts):        # chunk order
        acc += o["acc"]
        coll += o["coll"]
        dep += o["dep"]
        fates += o["fates"]
        top += o["top"]
        state[p0:p1] = o["state"]
        cross[:, p0:p1] = o["cross"].reshape(6, p1 - p0)
        tf.append(o["tf"][:cnt]); tt.append(o["tt"][:cnt]); tv.append(o["tv"][:cnt])
        steps = max(steps, int(o["steps"][0]))
    cat = lambda v, dt: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)
    return dict(acc={k: acc[i * nc:(i + 1) * nc] for i, k in enumerate(ACC_KEYS)}, coll=coll.reshape(3, n_cls * nc),
                dep=dep.reshape(2, nz), fates=dict(zip(FATE_KEYS, (float(v) for v in fates))), top_cls=top,
                state=state, cross=cross, trans=(cat(tf, np.intp), cat(tt, np.intp), cat(tv, float)), steps=steps)
