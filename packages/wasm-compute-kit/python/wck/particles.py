"""Charged droplet parcels through a periodic corona cell (kernels/src/ehd_particles.rs):
StoneLab's ehd_particles.track_period, compiled. Plain arrays in and out; the
StoneLab side (stonelab.ehd_particles) maps its grid, fields and conductors.

Conductors are (kind, params): ("disc", z0, r_end, half_thickness) for ehd.disc_sdf,
("rod", radius) for ehd.rod_sdf."""
import numpy as np

from . import backend
from ._backend import In, InOut

EXITED, WALL, EMITTER, FELL_BACK = 1, 2, 3, 4
_KIND = {"disc": 0, "rod": 1}


def _f(x):
    return np.ascontiguousarray(x, dtype=np.float64)


CHUNKS = 32      # parcels are split into this many chunks, whatever runs them: results never depend on thread count


def chunks(n, k=CHUNKS):
    """[(p0, p1)]: n parcels in at most k contiguous, non-empty chunks."""
    edges = np.linspace(0, n, min(k, n) + 1).round().astype(int) if n else np.zeros(1, int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def ehd_track(rf, zf, rc, zc, periodic, Er, Ez, E, n_ion, gas, conductors, r, q, a, w, cls, *, mobility, s,
              dt_max, cfl, settle, U_max, R, u_star, max_steps, n_classes, seed, D=None, wrap=False,
              faces=None):
    """Advance parcels (r, q at the cell entrance) to their fates. Fields are (nr, nz)
    cell arrays; gas = (u_r, u_z) cell arrays or None (pipe profile). Returns
    dict(r, q, state, wall, emit, rho_acc, ion_acc, steps): state per parcel 0 (stalled),
    EXITED, WALL or EMITTER; rho_acc / ion_acc per cell, not divided by volume.
    The parcels run in CHUNKS chunks (in parallel where backend().map can), summed in order.
    wrap: a parcel back through the entrance moves into the previous (identical) period,
    tracked by an offset, instead of being folded onto the entrance plane (the default,
    as before); right for recirculating gas flows. D: see ehd_track_inertial.
    faces: (v on r faces (nr + 1, nz), u on z faces (nr, nz)), a conservative (MAC)
    field: the gas velocity is then sampled from them (exactly divergence-free in
    each cell) instead of interpolated from the cell values."""
    nr, nz = len(rc), len(zc)
    flds = [Er, Ez, E, n_ion] + (list(gas) if gas is not None else [np.zeros((nr, nz))] * 2)
    if D is not None:                 # the gas's eddy diffusivity, in place of the pipe model's
        if gas is None:
            raise ValueError("D needs the gas velocity too")
        flds.append(D)
    fld = np.concatenate([_f(F).ravel() for F in flds])
    if faces is not None:             # conservative face velocities (v on r faces, u on z faces): Pollock sampling
        if gas is None:
            raise ValueError("faces needs the gas velocity too")
        v_f, u_f = (_f(x) for x in faces)
        if v_f.shape != (nr + 1, nz) or u_f.shape != (nr, nz):
            raise ValueError("faces: v (nr + 1, nz), u (nr, nz)")
        fld = np.concatenate([fld, v_f.ravel(), u_f.ravel()])
    if fld.size != (6 + (D is not None)) * nr * nz + (0 if faces is None else (2 * nr + 1) * nz):
        raise ValueError("ehd_track: fields must be (nr, nz)")
    kinds = np.array([_KIND[c[0]] for c in conductors] or [0], dtype=np.uint32)
    cpar = np.array([list(c[1:]) + [0.0] * (4 - len(c)) for c in conductors] or [[0.0] * 3], dtype=np.float64)
    par = np.array([mobility, s, dt_max, cfl, 1.0 if settle else 0.0, U_max, R, u_star, max_steps, n_classes,
                    1.0 if wrap else 0.0], dtype=np.float64)
    n = len(r)
    r_, q_ = _f(r).copy(), _f(q).copy()
    a_, w_ = _f(a), _f(w)
    cls_ = np.ascontiguousarray(cls, dtype=np.int32)
    state = np.zeros(n, np.int32)
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    grid = [nr, nz, In(_f(rf)), In(_f(zf)), In(_f(rc)), In(_f(zc)), int(bool(periodic)), In(fld), (int(gas is not None) | (2 if D is not None else 0) | (4 if faces is not None else 0)),
            len(conductors), In(kinds), In(cpar.ravel()), In(par), seed & 0xFFFFFFFF, seed >> 32]
    parts = []
    argsets = []
    for p0, p1 in chunks(n):
        o = dict(r=r_[p0:p1].copy(), q=q_[p0:p1].copy(), state=np.zeros(p1 - p0, np.int32), wall=np.zeros(n_classes),
                 emit=np.zeros(n_classes), rho=np.zeros(nr * nz), ion=np.zeros(nr * nz))
        parts.append((p0, p1, o))
        argsets.append(grid + [p0, p1 - p0, InOut(o["r"]), InOut(o["q"]), In(a_[p0:p1]), In(w_[p0:p1]), In(cls_[p0:p1]),
                               InOut(o["state"]), InOut(o["wall"]), InOut(o["emit"]), InOut(o["rho"]), InOut(o["ion"])])
    steps = backend().map("wck_ep_track", argsets)
    wall, emit = np.zeros(n_classes), np.zeros(n_classes)
    rho_acc, ion_acc = np.zeros(nr * nz), np.zeros(nr * nz)
    for p0, p1, o in parts:                       # in chunk order: the same sums however they ran
        r_[p0:p1], q_[p0:p1], state[p0:p1] = o["r"], o["q"], o["state"]
        wall += o["wall"]
        emit += o["emit"]
        rho_acc += o["rho"]
        ion_acc += o["ion"]
    return dict(r=r_, q=q_, state=state, wall=wall, emit=emit, rho_acc=rho_acc, ion_acc=ion_acc,
                steps=int(max(steps, default=0)))


def field_charge_step(a, q, E, n_ion, mobility, s, dt):
    """The kernel's charging step over arrays (q_new, dq/dt): checks against the Python reference."""
    a, q, E, n_ion = np.broadcast_arrays(_f(a), _f(q), _f(E), _f(n_ion))
    n = a.size
    qn, dq = np.zeros(n), np.zeros(n)
    backend().call("wck_ep_charge", n, In(a.ravel()), In(q.ravel()), In(E.ravel()), In(n_ion.ravel()), float(mobility),
                   float(s), float(dt), InOut(qn), InOut(dq))
    return qn.reshape(a.shape), dq.reshape(a.shape)


def ehd_track_inertial(rf, zf, rc, zc, periodic, Er, Ez, E, n_ion, gas, conductors, r, q, v, wf, a, w, cls, *,
                       mobility, s, dt_max, cfl, settle, U_max, R, u_star, max_steps, n_classes, seed, rho_p=998.0,
                       lift=True, rho_uv=0.4, brownian=True, dt_tl=0.1, g_z=-9.81, D=None,
                       faces=None, wall_law=None, wall_pdf=False):
    """ehd_track with inertial drops and a Langevin model of the fluid velocity
    they see (kernels/src/ehd_particles.rs, track_inertial). v, wf: (n, 3) per
    parcel in the (r, theta, z) frame -- velocity, and normalized fluid
    fluctuation -- with NaN in v[:, 0] for a parcel entering at rest relative to
    the gas. wall_pdf: the DNS (skewed, heavy-tailed) PDF of the wall-normal fluid
    velocity within y+ < 60 of the tube wall instead of a Gaussian, with its
    well-mixed drift (closes the diffusion-impaction regime, tau+ ~ 0.3-8);
    off by default, which reproduces the Gaussian model bit for bit.
    Returns ehd_track's dict plus v, wf."""
    nr, nz = len(rc), len(zc)
    flds = [Er, Ez, E, n_ion] + (list(gas) if gas is not None else [np.zeros((nr, nz))] * 2)
    if D is not None:                 # the gas's eddy diffusivity, in place of the pipe model's
        if gas is None:
            raise ValueError("D needs the gas velocity too")
        flds.append(D)
    fld = np.concatenate([_f(F).ravel() for F in flds])
    if faces is not None:             # conservative face velocities (v on r faces, u on z faces): Pollock sampling
        if gas is None:
            raise ValueError("faces needs the gas velocity too")
        v_f, u_f = (_f(x) for x in faces)
        if v_f.shape != (nr + 1, nz) or u_f.shape != (nr, nz):
            raise ValueError("faces: v (nr + 1, nz), u (nr, nz)")
        fld = np.concatenate([fld, v_f.ravel(), u_f.ravel()])
    if fld.size != (6 + (D is not None)) * nr * nz + (0 if faces is None else (2 * nr + 1) * nz):
        raise ValueError("ehd_track_inertial: fields must be (nr, nz)")
    kinds = np.array([_KIND[c[0]] for c in conductors] or [0], dtype=np.uint32)
    cpar = np.array([list(c[1:]) + [0.0] * (4 - len(c)) for c in conductors] or [[0.0] * 3], dtype=np.float64)
    par = np.array([mobility, s, dt_max, cfl, 1.0 if settle else 0.0, U_max, R, u_star, max_steps, n_classes, 1.0],
                   dtype=np.float64)
    if wall_law is None:      # a conservative (face) field keeps its own wall layer: continuity first
        wall_law = faces is None
    flags = (1 if wall_law else 0) | (2 if wall_pdf else 0)     # ipar[6]: flag bits
    ipar = np.array([rho_p, 1.0 if lift else 0.0, rho_uv, 1.0 if brownian else 0.0, dt_tl, g_z, float(flags)],
                    dtype=np.float64)
    n = len(r)
    r_, q_ = _f(r).copy(), _f(q).copy()
    v_, wf_ = _f(v).reshape(n, 3).copy(), _f(wf).reshape(n, 3).copy()
    a_, w_ = _f(a), _f(w)
    cls_ = np.ascontiguousarray(cls, dtype=np.int32)
    state = np.zeros(n, np.int32)
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    grid = [nr, nz, In(_f(rf)), In(_f(zf)), In(_f(rc)), In(_f(zc)), int(bool(periodic)), In(fld), (int(gas is not None) | (2 if D is not None else 0) | (4 if faces is not None else 0)),
            len(conductors), In(kinds), In(cpar.ravel()), In(par), In(ipar), seed & 0xFFFFFFFF, seed >> 32]
    parts, argsets = [], []
    for p0, p1 in chunks(n):
        o = dict(r=r_[p0:p1].copy(), q=q_[p0:p1].copy(), v=v_[p0:p1].ravel().copy(), wf=wf_[p0:p1].ravel().copy(),
                 state=np.zeros(p1 - p0, np.int32), wall=np.zeros(n_classes), emit=np.zeros(n_classes),
                 rho=np.zeros(nr * nz), ion=np.zeros(nr * nz))
        parts.append((p0, p1, o))
        argsets.append(grid + [p0, p1 - p0, InOut(o["r"]), InOut(o["q"]), InOut(o["v"]), InOut(o["wf"]), In(a_[p0:p1]),
                               In(w_[p0:p1]), In(cls_[p0:p1]), InOut(o["state"]), InOut(o["wall"]), InOut(o["emit"]),
                               InOut(o["rho"]), InOut(o["ion"])])
    steps = backend().map("wck_ep_track_inertial", argsets)
    wall, emit = np.zeros(n_classes), np.zeros(n_classes)
    rho_acc, ion_acc = np.zeros(nr * nz), np.zeros(nr * nz)
    for p0, p1, o in parts:                       # in chunk order: the same sums however they ran
        r_[p0:p1], q_[p0:p1], state[p0:p1] = o["r"], o["q"], o["state"]
        v_[p0:p1], wf_[p0:p1] = o["v"].reshape(-1, 3), o["wf"].reshape(-1, 3)
        wall += o["wall"]
        emit += o["emit"]
        rho_acc += o["rho"]
        ion_acc += o["ion"]
    return dict(r=r_, q=q_, v=v_, wf=wf_, state=state, wall=wall, emit=emit, rho_acc=rho_acc, ion_acc=ion_acc,
                steps=int(max(steps, default=0)))
