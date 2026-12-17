"""stonelab.spray_sst: k-omega SST in the spray tube (CFDConfig(turbulence="sst")).

Validated against: Colebrook friction of the developed SST pipe flow, the empty tube staying
developed with the developed pressure drop, Gnielinski wall heat transfer through the
resolved sublayer (turbulent Prandtl number 0.85, as the mixing-length model)."""
import numpy as np
import pytest

from stonelab.spray_cfd import CFDConfig, SprayCFD
from stonelab.spray_sst import developed_pipe_sst
from stonelab.spray_tower import CP_A, CP_V, MU_G, Inlet, graded_radial_faces

R = 0.1


def _inlet(U, RH=1.0, lwc=0.0, T=35.0):
    return Inlet(U=U, T_C=T, RH=RH, lwc_kg_m3=lwc, mist_mmd=10e-6, mist_gsd=1.5)


@pytest.mark.parametrize("Re", [2e4, 4e4, 8e4])
def test_developed_sst_friction_matches_colebrook(Re):
    rho = 1.15
    rf = graded_radial_faces(R, 48, 3e-5, 1.15)
    rc = 0.5 * (rf[1:] + rf[:-1])
    U = Re * MU_G / rho / (2 * R)
    *_, f = developed_pipe_sst(R, U, rc, rf, rho, MU_G)
    fc = 0.02
    for _ in range(50):
        fc = (1 / (-2 * np.log10(2.51 / (Re * np.sqrt(fc))))) ** 2
    assert abs(f / fc - 1) < 0.05


def test_sst_empty_tube_stays_developed():
    U = 0.06 / (np.pi * R ** 2)
    s = SprayCFD(R, 1.0, 2.5, _inlet(U), [], CFDConfig(turbulence="sst"))
    r = s.solve()
    assert abs(r.outlet["vapor_removed_frac"]) < 1e-9
    assert np.abs(s.u - s.u[:, :1]).max() < 0.05
    assert np.abs(s._sst.k / s._sst.k[:, :1] - 1).max() < 0.05
    expect = s.f_dev * 2.5 / (2 * R) * 0.5 * s.rho0 * U ** 2
    assert abs(r.outlet["dp_Pa"] / expect - 1) < 0.06


@pytest.mark.parametrize("Q", [0.055, 0.2])
def test_sst_wall_heat_transfer_matches_gnielinski(Q):
    U = Q / (np.pi * R ** 2)
    s = SprayCFD(R, 0.5, 2.5, _inlet(U, RH=0.1),
                 [], CFDConfig(wall_U=1e6, T_amb=25.0, outer_iters=6, min_outer=6, turbulence="sst"))
    r = s.solve()
    Tin, Tout, Tw = 35.0, r.outlet["T_out"], 25.0
    Qh = s.mdot_air * (CP_A + s.w_in * CP_V) * (Tin - Tout)
    dTlm = ((Tin - Tw) - (Tout - Tw)) / np.log((Tin - Tw) / (Tout - Tw))
    Nu = Qh / (2 * np.pi * R * 2.5 * dTlm) * 2 * R / 0.0265
    Re = U * 2 * R / 1.6e-5
    f = (0.79 * np.log(Re) - 1.64) ** -2
    Nu_g = (f / 8) * (Re - 1000) * 0.71 / (1 + 12.7 * np.sqrt(f / 8) * (0.71 ** (2 / 3) - 1)) * (1 + (2 * R / 2.5) ** (2 / 3))
    assert abs(Nu / Nu_g - 1) < 0.06
