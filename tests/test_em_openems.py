"""openEMS output parsing without openEMS: the FD HDF5 dump and probe files, in the layouts
openEMS v0.37 writes (structure taken from a real cavity run on Unity, 2026-10-22)."""

from __future__ import annotations

import numpy as np
import pytest

from stonelab.em.backends.openems import read_fd_dump

h5py = pytest.importorskip("h5py")


def _write_dump(path, axes, fields, freqs, version=0.3, order="NXYZ"):
    with h5py.File(path, "w") as h5:
        h5.attrs["openEMS_HDF5_version"] = version
        mesh = h5.create_group("Mesh")
        for name, a in zip("xyz", axes):
            mesh[name] = a
        fd = h5.create_group("FieldData").create_group("FD")
        fd.attrs["frequency"] = np.array(freqs)
        for i, (e, f) in enumerate(zip(fields, freqs)):
            ds = fd.create_dataset(f"f{i}", data=e.astype(np.complex64))
            ds.attrs["d_order"] = order
            ds.attrs["frequency"] = f


def test_fd_dump_comes_back_zyx_with_zyx_components(tmp_path):
    axes = (np.linspace(0, 0.1, 5), np.linspace(0, 0.06, 4), np.linspace(0, 0.08, 3))
    X, Y, Z = np.meshgrid(*axes, indexing="ij")  # openEMS: (x, y, z)
    e = np.stack([X + 1j, 2 * Y, 3 * Z])  # Ex, Ey, Ez distinguishable
    _write_dump(tmp_path / "E.h5", axes, [e], [2.4e9])
    (got_axes, got), = read_fd_dump(tmp_path / "E.h5", [2.4e9])
    assert got.shape == (3, 3, 4, 5)
    np.testing.assert_allclose(got[2], np.transpose(X, (2, 1, 0)) + 1j, rtol=1e-6)  # Ex last
    np.testing.assert_allclose(got[0], 3 * np.transpose(Z, (2, 1, 0)), rtol=1e-6)  # Ez first
    np.testing.assert_allclose(got_axes[0], axes[0])


@pytest.mark.parametrize("kw,message", [({"version": 0.2}, "format"), ({"order": "NZYX"}, "d_order")])
def test_fd_dump_rejects_layouts_it_does_not_know(tmp_path, kw, message):
    axes = (np.arange(2.0), np.arange(2.0), np.arange(2.0))
    _write_dump(tmp_path / "E.h5", axes, [np.zeros((3, 2, 2, 2))], [1e9], **kw)
    with pytest.raises(ValueError, match=message):
        read_fd_dump(tmp_path / "E.h5", [1e9])


def test_fd_dump_checks_the_frequency(tmp_path):
    axes = (np.arange(2.0), np.arange(2.0), np.arange(2.0))
    _write_dump(tmp_path / "E.h5", axes, [np.zeros((3, 2, 2, 2))], [1e9])
    with pytest.raises(ValueError, match="expected"):
        read_fd_dump(tmp_path / "E.h5", [2e9])
