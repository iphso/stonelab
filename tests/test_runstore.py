"""stonelab.runstore: durable run records (round trip, run-id determinism, atomic concurrent writes,
and that recording a solve does not change it)."""
import json
import multiprocessing as mp
import os
from dataclasses import dataclass, field

import numpy as np
import pytest

from stonelab import runstore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("STONELAB_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("STONELAB_RECORD", raising=False)
    return tmp_path / "runs"


@dataclass
class _Cfg:
    nr: int = 8
    tol: float = 1e-4
    mode: str = "a"
    grav: tuple = (0.0, 0.0, -9.81)
    extra: dict = field(default_factory=dict)


def test_round_trip(store):
    T = np.random.default_rng(0).random((8, 20))
    rid = runstore.record("toy", _Cfg(), dict(dp=1.5, fates=dict(top=0.1, wall=0.9), by_bin=np.arange(3.0),
                                              big=np.ones((8, 20))),
                          fields={"T": T, "grid/g/rc": np.linspace(0, 1, 8), "grid/g/zc": np.linspace(0, 2, 20)},
                          traces={"res": [1.0, 0.1, 0.01]}, design_id="toy-0001", grids={"g": (8, 20)})
    run = runstore.load(rid)
    rec = run.record
    assert rec["config"]["nr"] == 8 and rec["config"]["__class__"].endswith("_Cfg")
    assert rec["config"]["grav"] == [0.0, 0.0, -9.81]
    assert rec["outputs"]["fates"]["wall"] == 0.9 and rec["outputs"]["by_bin"] == [0.0, 1.0, 2.0]
    f = run.fields()
    assert np.array_equal(f["T"], T) and f["T"].dtype == T.dtype
    assert np.array_equal(f["out/big"], np.ones((8, 20)))           # large output arrays go to the fields
    assert rec["fields"]["manifest"]["T"]["loc"] == "cell"
    assert np.allclose(run.traces()["res"], [1.0, 0.1, 0.01])
    assert rec["traces"]["summary"]["res"]["last"] == 0.01
    rows = runstore.query(solver="toy", design_id="toy-0001")
    assert [r["run_id"] for r in rows] == [rid]
    assert runstore.query(nr=8)[0]["run_id"] == rid and runstore.query(nr=9) == []
    assert rows[0]["outputs"]["fates.top"] == 0.1
    # identical inputs on identical code: one copy, same id
    assert runstore.record("toy", _Cfg(), dict(dp=2.0)) == rid
    assert len(runstore.index()) == 1
    tab = runstore.training_table(solver="toy")
    assert len(tab["run_id"]) == 1
    # crash between rename and index append: reindex recovers
    (store / "index.jsonl").unlink()
    assert runstore.reindex() == 1 and runstore.index()[0]["run_id"] == rid


def test_run_id_deterministic_and_sensitive():
    code = dict(stonelab=dict(sha="abc", diff_sha=None), wck=None)
    d = runstore.describe
    a = runstore.make_run_id("s", d(_Cfg()), code)
    assert a == runstore.make_run_id("s", d(_Cfg()), code)
    assert a == runstore.make_run_id("s", json.loads(json.dumps(d(_Cfg()))), code)
    assert a != runstore.make_run_id("s", d(_Cfg(tol=2e-4)), code)
    assert a != runstore.make_run_id("s2", d(_Cfg()), code)
    assert a != runstore.make_run_id("s", d(_Cfg()), dict(stonelab=dict(sha="abd", diff_sha=None), wck=None))
    assert a != runstore.make_run_id("s", d(_Cfg()), dict(stonelab=dict(sha="abc", diff_sha="x"), wck=None))
    # arrays enter by content hash; closures by their captured values
    x = np.linspace(0, 1, 100)
    assert d(dict(a=x)) == d(dict(a=x.copy())) and d(dict(a=x)) != d(dict(a=x + 1e-15))

    def mk(z0):
        return lambda r: r - z0
    assert d(mk(1.0)) == d(mk(1.0)) and d(mk(1.0)) != d(mk(2.0))


def _writer(args):
    root, k, n = args
    os.environ["STONELAB_RUNS"] = root
    ids = []
    for i in range(n):
        ids.append(runstore.record("conc", dict(proc=k, i=i), dict(x=float(i)),
                                   fields={"a": np.full((16, 16), float(k * 1000 + i))}))
        if i % 5 == 0:   # every process also writes a shared duplicate: exactly one copy must survive
            ids.append(runstore.record("conc", dict(shared=i), dict(x=-1.0), fields={"a": np.zeros((16, 16))}))
    return ids


def test_concurrent_writers(store):
    n_proc, n = 4, 25
    with mp.get_context("spawn").Pool(n_proc) as p:
        out = p.map(_writer, [(str(store), k, n) for k in range(n_proc)])
    ids = {i for o in out for i in o}
    lines = [json.loads(line) for line in open(store / "index.jsonl")]       # every line is whole JSON
    assert len(lines) == len({x["run_id"] for x in lines}) == len(ids) == n_proc * n + len(range(0, n, 5))
    assert not list((store / "tmp").iterdir())                               # no leftovers
    for x in lines:
        r = runstore.load(x["run_id"])
        if "proc" in r["config"]:
            assert r.fields()["a"][0, 0] == r["config"]["proc"] * 1000 + r["config"]["i"]


def test_hook_records_failure_and_never_breaks(store, monkeypatch):
    @runstore.recorded("toy.fn")
    def f(cfg, boom=False):
        if boom:
            raise ValueError("boom")
        return dict(y=cfg.nr * 2)

    assert f(_Cfg()) == dict(y=16)
    assert runstore.index() == []                       # off by default
    monkeypatch.setenv("STONELAB_RECORD", "1")
    assert f(_Cfg()) == dict(y=16)
    with pytest.raises(ValueError):
        f(_Cfg(nr=3), boom=True)
    rows = {r["status"]: r for r in runstore.query(solver="toy.fn")}
    assert set(rows) == {"ok", "failed"} and rows["ok"]["outputs"]["y"] == 16
    assert "boom" in runstore.load(rows["failed"]["run_id"])["error"]
    # a recorder failure is a warning, not an exception
    monkeypatch.setattr(runstore, "record", lambda *a, **k: 1 / 0)
    with pytest.warns(RuntimeWarning):
        assert f(_Cfg(nr=5)) == dict(y=10)


def _tiny_cfd():
    from stonelab.spray_cfd import CFDConfig, SprayCFD
    from stonelab.spray_tower import Inlet, Injector
    R = 0.15
    U = 0.15 / (np.pi * R ** 2)
    inl = Inlet(U=U, T_C=35.0, RH=1.0, lwc_kg_m3=2e-3, mist_mmd=15e-6, mist_gsd=1.6)
    inj = [Injector(z=1.0, flow_kg_s=2 / 60, T_C=20, d_mmd=60e-6, v0=10)]
    return SprayCFD(R, 1.0, 2.5, inl, inj, CFDConfig(nr=12, dz=0.05, n_per_bin=20, outer_iters=4, min_outer=2,
                                                     n_mist_bins=2, n_spray_bins=2, simple_first=20,
                                                     simple_per_outer=5))


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float) and np.isnan(a):
        return np.isnan(b)
    return a == b


def test_spray_cfd_identical_with_recording_on_off(store, monkeypatch):
    s0 = _tiny_cfd()
    r0 = s0.solve()
    monkeypatch.setenv("STONELAB_RECORD", "1")
    s1 = _tiny_cfd()
    with runstore.recording(design_id="tiny-0001") as ids:
        r1 = s1.solve()
    assert _same(r0.outlet, r1.outlet) and _same(r0.fates, r1.fates) and _same(r0.diag, r1.diag)
    for k in ("u", "v", "p", "T", "w", "N", "M"):
        assert np.array_equal(getattr(s0, k), getattr(s1, k))
    assert len(ids) == 1
    run = runstore.load(ids[0])
    assert run["solver"] == "spray_cfd" and run["design_id"] == "tiny-0001"
    assert run["status"] in ("ok", "oscillating")
    f = run.fields()
    assert np.array_equal(f["state/T"], s1.T) and np.array_equal(f["state/u"], s1.u)
    assert f["state/N"].shape == (2, s1.nr, s1.nz) and "src/Fz" in f and "grid/tube/zf" in f
    assert "phi" not in " ".join(f)                     # the dense coupling matrix is not a field
    assert run["fields"]["manifest"]["state/u"]["loc"] == "zface"
    assert run["config"]["cfg"]["nozzle_cd"] > 0          # every field, defaults included
    assert "convergence/dp" in run.traces()
    # the same solve again: same run id, stored once
    with runstore.recording() as ids2:
        _tiny_cfd().solve()
    assert ids2 == ids and len(runstore.index()) == 1
    X, rid, ch, _ = runstore.field_tensor(names=("state/T", "state/u", "state/N"), shape=(8, 16))
    assert X.shape == (1, 4, 8, 16) and rid == ids and ch[-1] == "state/N[1]"
    assert np.isfinite(X).all()
