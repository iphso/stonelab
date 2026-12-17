"""Run store: a durable record of every expensive simulation run, for later training of
(joint) neural surrogates across StoneLab's solvers. See docs/runstore.md.

One directory per run under the data root (``$STONELAB_RUNS``, which must be set; keep it
outside the git repo) plus an append-only
``index.jsonl``::

    <root>/index.jsonl                    one JSON line per run (summary + flat inputs/outputs)
    <root>/runs/<id[:2]>/<id>/record.json  full record (inputs, outputs, provenance, manifests)
    <root>/runs/<id[:2]>/<id>/fields.npz   solved fields + grid geometry (compressed), if any
    <root>/runs/<id[:2]>/<id>/traces.npz   per-iteration convergence traces, if any

Writers are safe to run concurrently in many processes: a run directory is
assembled under ``<root>/tmp`` and renamed into place (atomic; a second writer
of the same run_id loses the rename and drops its copy), and each index line is
one ``os.write`` on an ``O_APPEND`` descriptor held under ``flock``.

Recording is opt-in and never changes a solve: the hooked entry points
(``@hook``) only read their arguments before the call and the returned state
after it; any failure inside the recorder is a warning, never an exception.

    STONELAB_RECORD=1   record the outermost hooked call (=all: nested calls too)
    with runstore.recording(design_id="tower-d300-u2"): cfd.solve()
    runstore.record("my_solver", config, outputs, fields={...})
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import fcntl
import functools
import hashlib
import io
import json
import math
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import warnings
from pathlib import Path

import numpy as np

SCHEMA = 1
INLINE_MAX = 32            # arrays up to this many elements are stored inline in the JSON config/outputs
_HERE = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# data root
# ---------------------------------------------------------------------------

def root(path=None) -> Path:
    """The data root: `path`, else $STONELAB_RUNS (an error when neither is given)."""
    where = path or os.environ.get("STONELAB_RUNS")
    if not where:
        raise RuntimeError("runstore: set STONELAB_RUNS to the run store's data root (outside the repo)")
    p = Path(where).expanduser()
    return p


def run_dir(run_id, data_root=None) -> Path:
    return root(data_root) / "runs" / run_id[:2] / run_id


# ---------------------------------------------------------------------------
# canonical JSON description of inputs
# ---------------------------------------------------------------------------

def _qualname(obj):
    t = obj if isinstance(obj, type) else type(obj)
    return f"{t.__module__}.{t.__qualname__}"


def array_sha(a) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()[:24]


def describe(obj, arrays=None, path="", _depth=0):
    """Canonical JSON-able description of an input. Dataclasses list EVERY field (defaults
    included, so a later default change cannot make an old run ambiguous); arrays above
    INLINE_MAX elements become {"__ndarray__": sha, shape, dtype} and, if `arrays` is a dict,
    are put there under `path` (input fields); callables are named with their closure values."""
    if _depth > 12:
        return {"__repr__": repr(obj)[:200]}
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else repr(f)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size <= INLINE_MAX and obj.dtype.kind in "biuf":
            return describe(obj.tolist(), arrays, path, _depth + 1)
        if arrays is not None and obj.dtype.kind in "biufc":
            arrays[path or "array"] = obj
        return {"__ndarray__": array_sha(obj) if obj.dtype.kind != "O" else repr(obj)[:200],
                "shape": list(obj.shape), "dtype": obj.dtype.str, "field": path or None}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        d = {"__class__": _qualname(obj)}
        for f in dataclasses.fields(obj):
            d[f.name] = describe(getattr(obj, f.name, None), arrays, f"{path}/{f.name}" if path else f.name, _depth + 1)
        return d
    if isinstance(obj, dict):
        return {str(k): describe(v, arrays, f"{path}/{k}" if path else str(k), _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [describe(v, arrays, f"{path}/{i}" if path else str(i), _depth + 1) for i, v in enumerate(obj)]
    if callable(obj) and hasattr(obj, "__code__"):
        d = {"__callable__": f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', '?')}"}
        cl = getattr(obj, "__closure__", None)
        if cl:
            d["closure"] = {n: describe(c.cell_contents, None, "", _depth + 1)
                            for n, c in zip(obj.__code__.co_freevars, cl)}
        dflt = getattr(obj, "__defaults__", None)
        if dflt:
            d["defaults"] = describe(list(dflt), None, "", _depth + 1)
        return d
    if callable(obj):
        return {"__callable__": _qualname(obj)}
    if hasattr(obj, "__dict__"):
        # a plain object: its scalar state and the hashes of its arrays (not its matrices/factorizations)
        d = {"__object__": _qualname(obj)}
        for k, v in sorted(vars(obj).items()):
            if k.startswith("_"):
                continue
            if isinstance(v, (bool, int, float, str, np.integer, np.floating)) or v is None:
                d[k] = describe(v)
            elif isinstance(v, np.ndarray) and v.dtype.kind in "biuf":
                d[k] = {"__ndarray__": array_sha(v), "shape": list(v.shape), "dtype": v.dtype.str}
        return d
    return {"__repr__": repr(obj)[:200]}


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def flatten(d, prefix="", out=None, sep="."):
    """Nested dict -> {"a.b.c": scalar}. Lists of scalars are kept as lists; other values dropped."""
    out = {} if out is None else out
    if isinstance(d, dict):
        for k, v in d.items():
            if str(k).startswith("__") and k != "__class__":
                continue
            flatten(v, f"{prefix}{sep}{k}" if prefix else str(k), out, sep)
    elif isinstance(d, (list, tuple)) and d and all(isinstance(v, dict) for v in d):
        for i, v in enumerate(d):
            flatten(v, f"{prefix}{sep}{i}", out, sep)
    else:
        out[prefix] = d
    return out


def jsonable(obj, big=None, path=""):
    """Outputs -> JSON-able. Arrays above INLINE_MAX go to `big` (fields) under `path`."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else repr(f)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "biuf" and obj.size <= INLINE_MAX:
            return jsonable(obj.tolist())
        if big is not None and obj.dtype.kind in "biufc":
            big[path] = obj
        return {"__ndarray__": list(obj.shape), "field": path}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: jsonable(getattr(obj, f.name), big, f"{path}/{f.name}" if path else f.name)
                for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): jsonable(v, big, f"{path}/{k}" if path else str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, big, f"{path}/{i}" if path else str(i)) for i, v in enumerate(obj)]
    return repr(obj)[:200]


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------

def _git(cwd, *args):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=20)
        return r.stdout.decode(errors="replace") if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_version(path) -> dict:
    """{sha, branch, dirty, diff_sha} of the git checkout containing `path` ("unknown" if none).
    dirty counts tracked files only; diff_sha hashes `git diff HEAD`, so two dirty runs on
    different uncommitted code get different run ids."""
    path = str(path)
    sha = _git(path, "rev-parse", "HEAD")
    if not sha:
        return dict(sha="unknown", branch=None, dirty=None, diff_sha=None)
    st = _git(path, "status", "--porcelain", "--untracked-files=no") or ""
    diff = _git(path, "diff", "HEAD") or "" if st.strip() else ""
    return dict(sha=sha.strip(), branch=(_git(path, "rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None,
                dirty=bool(st.strip()), diff_sha=hashlib.sha256(diff.encode()).hexdigest()[:16] if diff else None)


_CODE = None
_CODE_LOCK = threading.Lock()


def code_version() -> dict:
    """Provenance of the running code (cached per process): StoneLab's git state and that of the
    kernel library (wasm-compute-kit) gridsolve would load, plus interpreter/numpy versions."""
    global _CODE
    with _CODE_LOCK:
        if _CODE is None:
            v = dict(stonelab=git_version(_HERE.parent), python=platform.python_version(), numpy=np.__version__)
            v["stonelab"]["src"] = str(_HERE.parent)
            wck = None
            try:
                from . import gridsolve
                wck = gridsolve.wck()
            except Exception:          # noqa: BLE001 - provenance must never fail a run
                wck = None
            if wck is not None:
                p = Path(wck.__file__).resolve().parent
                v["wck"] = dict(git_version(p), path=str(p), version=getattr(wck, "__version__", None),
                                backend=wck.backend().kind)
            else:
                v["wck"] = None
            try:
                import scipy
                v["scipy"] = scipy.__version__
            except ImportError:
                pass
            _CODE = v
        return _CODE


def _code_key(code):
    """The part of the code version that enters the run id."""
    if not isinstance(code, dict):
        return code
    s = code.get("stonelab") or {}
    w = code.get("wck") or {}
    return dict(stonelab=[s.get("sha"), s.get("diff_sha")], wck=[w.get("sha"), w.get("diff_sha")] if w else None)


def make_run_id(solver, inputs, code=None) -> str:
    """Content hash of (solver, canonical inputs, code version). Deterministic: the same inputs on
    the same code give the same id (and the store keeps one copy)."""
    code = code_version() if code is None else code
    blob = canonical_json(dict(solver=solver, inputs=inputs, code=_code_key(code)))
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _threads():
    d = {k: os.environ.get(k) for k in ("WCK_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
         if os.environ.get(k) is not None}
    d["cpu_count"] = os.cpu_count()
    try:
        d["affinity"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return d


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

def _npz_bytes(arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def _write_file(path: Path, data: bytes):
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def append_index(line: dict, data_root=None):
    """One index line: a single write() on an O_APPEND fd under an exclusive flock."""
    r = root(data_root)
    r.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(line, separators=(",", ":"), default=str) + "\n").encode()
    fd = os.open(r / "index.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            n = os.write(fd, data)
            if n != len(data):
                raise OSError(f"short index write {n}/{len(data)}")
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _field_manifest(fields, grids):
    """Per field: shape, dtype, and where it lives on its grid (inferred from the shape)."""
    man = {}
    for k, v in fields.items():
        v = np.asarray(v)
        ent = dict(shape=list(v.shape), dtype=v.dtype.str)
        g = None
        for gname, gdims in grids.items():
            if len(gdims) != 2:         # 3-D grids give their locations explicitly (record(manifest=))
                continue
            nr, nz = gdims
            sh = v.shape[-2:] if v.ndim >= 2 else None
            if sh == (nr, nz):
                g = (gname, "cell")
            elif sh == (nr, nz + 1):
                g = (gname, "zface")
            elif sh == (nr + 1, nz):
                g = (gname, "rface")
            elif v.ndim == 1 and len(v) == nz:
                g = (gname, "z")
            elif v.ndim == 1 and len(v) == nr:
                g = (gname, "r")
            if g:
                break
        if g:
            ent["grid"], ent["loc"] = g
            if v.ndim > 2 and g[1] in ("cell", "zface", "rface"):
                ent["components"] = list(v.shape[:-2])
        man[k] = ent
    return man


def _merge_manifest(man, extra):
    for k, v in (extra or {}).items():
        if k in man:
            man[k].update(v)
    return man


def _summarize_traces(traces):
    out = {}
    for k, v in traces.items():
        a = np.asarray(v)
        if a.ndim == 1 and a.size and a.dtype.kind in "biuf":
            a = a.astype(float)
            fin = a[np.isfinite(a)]
            out[k] = dict(n=int(a.size), first=float(a[0]), last=float(a[-1]),
                          min=float(fin.min()) if fin.size else None, max=float(fin.max()) if fin.size else None)
    return out


def record(solver, config, outputs=None, fields=None, traces=None, *, design=None, design_id=None, status="ok",
           error=None, wall_time=None, solver_version=None, code=None, source="live", tags=None, grids=None,
           parent_run=None, group=None, timestamp=None, host=None, threads=None, extra=None, data_root=None,
           run_id=None, id_inputs=None, manifest=None) -> str:
    """Store one run; returns its run_id (an existing identical run is not written twice).

    solver      name of the solver tier ("spray_cfd", "ehd.solve_corona", "solver3d", ...)
    config      the full input configuration (anything `describe` handles: dataclasses, dicts, arrays)
    outputs     scalar outputs (nested dicts fine; large arrays are moved into the fields)
    fields      {name: array} solved fields; put grid coordinates in as "grid/<name>/<coord>"
    traces      {name: 1-D array} per-iteration convergence traces
    design      the design parameters (e.g. a design dict); design_id its library id
    status      "ok" | "failed" | "oscillating" (| any convergence status string)
    grids       {grid_name: (nr, nz)} so the manifest can say where each field lives; a 3-D grid
                (e.g. {"cart": (nz, ny, nx)}) gives its fields' locations through `manifest`
    manifest    {field: {grid, loc, ...}} merged over the inferred manifest (3-D locations: cell3d,
                xface, yface, zface; cell2d for plane statistics)
    id_inputs   what to hash for the run id instead of (config, design) (e.g. backfill provenance)
    """
    code = code_version() if code is None else code
    in_arrays = {}
    cfg_desc = describe(config, in_arrays, "input")
    des_desc = describe(design, in_arrays, "design") if design is not None else None
    if run_id is None:
        run_id = make_run_id(solver, id_inputs if id_inputs is not None else dict(config=cfg_desc, design=des_desc),
                             code)
    d = run_dir(run_id, data_root)
    if d.exists():
        return run_id
    big = {}
    outs = jsonable(outputs or {}, big, "out")
    fields = dict(fields or {})
    for k, v in in_arrays.items():
        fields.setdefault(k, v)
    for k, v in big.items():
        fields.setdefault(k, v)
    fields = {k: np.asarray(v) for k, v in fields.items() if v is not None}
    traces = {k: np.asarray(v) for k, v in (traces or {}).items() if v is not None}
    ts = timestamp or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    sv = solver_version or (code.get("stonelab", {}) if isinstance(code, dict) else {})
    rec = dict(schema=SCHEMA, run_id=run_id, solver=solver, solver_version=sv, code=code, timestamp=ts,
               host=host if host is not None else socket.gethostname(), wall_time_s=wall_time,
               threads=threads if threads is not None else _threads(), status=status, error=error,
               source=source, design_id=design_id, design=des_desc, parent_run=parent_run, group=group,
               tags=list(tags or []), config=cfg_desc, outputs=outs,
               fields=dict(file="fields.npz", manifest=_merge_manifest(_field_manifest(fields, grids or {}), manifest),
                           grids=grids or {})
               if fields else None,
               traces=dict(file="traces.npz", names=sorted(traces), summary=_summarize_traces(traces)) if traces else None,
               extra=jsonable(extra) if extra else None)
    r = root(data_root)
    tmp = r / "tmp" / f"{run_id}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        _write_file(tmp / "record.json", json.dumps(rec, indent=1, default=str).encode())
        if fields:
            _write_file(tmp / "fields.npz", _npz_bytes(fields))
        if traces:
            _write_file(tmp / "traces.npz", _npz_bytes(traces))
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(tmp, d)          # atomic; fails if another writer got there first
        except OSError:
            if d.exists():
                _rmtree(tmp)
                return run_id
            raise
    except BaseException:
        _rmtree(tmp)
        raise
    append_index(index_line(rec, d), data_root)
    return run_id


def _rmtree(p):
    import shutil
    shutil.rmtree(p, ignore_errors=True)


def _scalars(flat):
    return {k: v for k, v in flat.items() if isinstance(v, (int, float, str, bool)) or v is None}


def index_line(rec, d=None):
    """The index entry of a record: summary + flattened scalar inputs and outputs."""
    sv = rec.get("solver_version") or {}
    return dict(run_id=rec["run_id"], solver=rec["solver"], sha=(sv.get("sha") or "unknown")[:12],
                dirty=sv.get("dirty"), timestamp=rec["timestamp"], host=rec.get("host"),
                wall_time_s=rec.get("wall_time_s"), status=rec["status"], source=rec.get("source"),
                design_id=rec.get("design_id"), parent_run=rec.get("parent_run"), group=rec.get("group"),
                tags=rec.get("tags") or [], has_fields=bool(rec.get("fields")), has_traces=bool(rec.get("traces")),
                path=f"runs/{rec['run_id'][:2]}/{rec['run_id']}",
                inputs=_scalars(flatten(rec.get("config") or {})),
                design=_scalars(flatten(rec.get("design") or {})) if rec.get("design") else None,
                outputs=_scalars(flatten(rec.get("outputs") or {})))


def reindex(data_root=None) -> int:
    """Rebuild index.jsonl from the run directories (after a crash between rename and append)."""
    r = root(data_root)
    lines = []
    for p in sorted((r / "runs").glob("*/*/record.json")):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        lines.append(index_line(rec, p.parent))
    lines.sort(key=lambda x: x["timestamp"] or "")
    tmp = r / f"index.jsonl.{os.getpid()}.tmp"
    tmp.write_text("".join(json.dumps(x, separators=(",", ":"), default=str) + "\n" for x in lines))
    os.replace(tmp, r / "index.jsonl")
    return len(lines)


# ---------------------------------------------------------------------------
# reading / query
# ---------------------------------------------------------------------------

def index(data_root=None):
    """All index lines (deduplicated by run_id; malformed lines skipped)."""
    p = root(data_root) / "index.jsonl"
    if not p.exists():
        return []
    seen, out = set(), []
    with open(p, "rb") as f:
        for raw in f:
            try:
                x = json.loads(raw)
            except ValueError:
                continue
            if x.get("run_id") in seen:
                continue
            seen.add(x.get("run_id"))
            out.append(x)
    return out


def _get(row, key):
    if key in row:
        return row[key]
    for sect in ("inputs", "outputs", "design"):
        s = row.get(sect) or {}
        if key in s:
            return s[key]
        if key.startswith(sect + ".") and key[len(sect) + 1:] in s:
            return s[key[len(sect) + 1:]]
    return None


def query(solver=None, design_id=None, status=None, source=None, since=None, until=None, has_fields=None,
          tag=None, where=None, data_root=None, **eq):
    """Filter the index. solver/design_id/status/source: exact value, list, or prefix ending in "*";
    since/until: ISO date strings; where: callable(row) -> bool or {key: value}; any other keyword
    is an equality test on a flat input/output/design key (dots as "__": cfg__nr=20)."""
    def match(v, want):
        if want is None:
            return True
        if isinstance(want, (list, tuple, set)):
            return v in want
        if isinstance(want, str) and want.endswith("*"):
            return isinstance(v, str) and v.startswith(want[:-1])
        return v == want
    conds = dict((k.replace("__", "."), v) for k, v in eq.items())
    if isinstance(where, dict):
        conds.update(where)
        where = None
    out = []
    for row in index(data_root):
        if not (match(row.get("solver"), solver) and match(row.get("design_id"), design_id)
                and match(row.get("status"), status) and match(row.get("source"), source)):
            continue
        ts = row.get("timestamp") or ""
        if since and ts < since or until and ts > until:
            continue
        if has_fields is not None and bool(row.get("has_fields")) != has_fields:
            continue
        if tag is not None and tag not in (row.get("tags") or []):
            continue
        if any(_get(row, k) != v for k, v in conds.items()):
            continue
        if where is not None and not where(row):
            continue
        out.append(row)
    return out


class Run:
    """A stored run: .record (dict), .fields() / .traces() (dict of arrays, loaded lazily)."""

    def __init__(self, run_id, data_root=None):
        self.run_id = run_id
        self.dir = run_dir(run_id, data_root)
        self.record = json.loads((self.dir / "record.json").read_text())

    def __getitem__(self, k):
        return self.record[k]

    def _npz(self, name):
        p = self.dir / name
        if not p.exists():
            return {}
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def fields(self):
        return self._npz("fields.npz")

    def traces(self):
        return self._npz("traces.npz")

    def __repr__(self):
        r = self.record
        return f"Run({self.run_id}, {r['solver']}, {r['status']}, design={r.get('design_id')})"


def load(run_id, data_root=None) -> Run:
    return Run(run_id, data_root)


def to_frame(rows, sections=("inputs", "design", "outputs")):
    """Index rows -> pandas DataFrame if pandas is installed, else {column: numpy array}."""
    flat = []
    for r in rows:
        f = {k: r.get(k) for k in ("run_id", "solver", "design_id", "status", "source", "timestamp", "sha",
                                   "wall_time_s", "has_fields")}
        for s in sections:
            for k, v in (r.get(s) or {}).items():
                f[f"{s}.{k}"] = v
        flat.append(f)
    try:
        import pandas as pd
        return pd.DataFrame(flat)
    except ImportError:
        cols = sorted({k for f in flat for k in f})
        return {c: np.array([f.get(c) for f in flat], dtype=object) for c in cols}


# ---------------------------------------------------------------------------
# hooks
# ---------------------------------------------------------------------------

_tls = threading.local()


def _stack():
    s = getattr(_tls, "stack", None)
    if s is None:
        s = _tls.stack = []
    return s


def _ctx():
    s = getattr(_tls, "ctx", None)
    if s is None:
        s = _tls.ctx = []
    return s


def _mode():
    """None (off), "outer" or "all"."""
    for c in reversed(_ctx()):
        if c.get("record") is not None:
            return c["record"] or None
    v = os.environ.get("STONELAB_RECORD", "").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return None
    return "all" if v == "all" else "outer"


def _context_meta():
    meta = dict(design_id=os.environ.get("STONELAB_DESIGN_ID") or None, tags=[], group=None, extra={})
    if os.environ.get("STONELAB_RUN_TAGS"):
        meta["tags"] += [t for t in os.environ["STONELAB_RUN_TAGS"].split(",") if t]
    for c in _ctx():
        for k in ("design_id", "group", "data_root", "design"):
            if c.get(k) is not None:
                meta[k] = c[k]
        meta["tags"] += list(c.get("tags") or [])
        meta["extra"].update(c.get("extra") or {})
    return meta


@contextlib.contextmanager
def recording(design_id=None, tags=None, group=None, design=None, record="outer", data_root=None, **extra):
    """Turn recording on inside the block (record=None leaves the env var in charge, False turns it
    off) and attach metadata to every run recorded in it: the design id (e.g. a design library id),
    tags, a group id that ties the stages of one pipeline evaluation together (default: a fresh
    id), the design parameters, and free-form extra. Yields a list that collects the run ids."""
    c = dict(record=record if record is not False else "", design_id=design_id, tags=tags, design=design,
             group=group or uuid.uuid4().hex[:12], data_root=data_root, extra=extra, runs=[])
    _ctx().append(c)
    try:
        yield c["runs"]
    finally:
        _ctx().remove(c)


context = recording


_ADAPTERS = {}


def adapter(solver):
    """Register an adapter for a hooked solver: a class with
    pre(args, kwargs) -> dict(config=..., design=..., grids=...)  (read-only, before the call)
    post(args, kwargs, result, pre) -> dict(outputs, fields, traces, status)  (read-only, after)."""
    def deco(cls):
        _ADAPTERS[solver] = cls()
        return cls
    return deco


class GenericAdapter:
    def pre(self, args, kwargs):
        return dict(config=dict(args=list(args), kwargs=kwargs))

    def post(self, args, kwargs, result, pre):
        fields = {}
        outs = jsonable(result, fields, "out")
        return dict(outputs=outs if isinstance(outs, dict) else dict(result=outs), fields=fields)


def hook(solver):
    """Decorator for a solver entry point: records the call when recording is on (STONELAB_RECORD
    or `recording()`), otherwise a plain pass-through. Recording never alters the call: the
    adapter reads arguments before and the returned state after; recorder errors are warnings."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            mode = _mode()
            st = _stack()
            if mode is None or (st and mode != "all"):
                if st:
                    st[-1]["nested"].append(solver)
                return fn(*args, **kwargs)
            ad = _ADAPTERS.get(solver) or GenericAdapter()
            try:
                pre = ad.pre(args, kwargs)
            except Exception as e:      # noqa: BLE001
                warnings.warn(f"runstore: {solver} pre-capture failed ({e!r}); not recording", RuntimeWarning)
                return fn(*args, **kwargs)
            frame = dict(solver=solver, nested=[], run_id=None)
            st.append(frame)
            t0 = time.time()
            try:
                result = fn(*args, **kwargs)
            except BaseException as e:
                st.pop()
                _safe_record(solver, pre, dict(outputs={}, status="failed"), time.time() - t0,
                             error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=8)}", frame=frame)
                raise
            st.pop()
            wall = time.time() - t0
            try:
                post = ad.post(args, kwargs, result, pre)
            except Exception as e:      # noqa: BLE001
                warnings.warn(f"runstore: {solver} post-capture failed ({e!r}); recording scalars only",
                              RuntimeWarning)
                post = dict(outputs={}, status="ok", capture_error=repr(e))
            _safe_record(solver, pre, post, wall, frame=frame)
            return result
        wrapper.__runstore_solver__ = solver
        return wrapper
    return deco


def _safe_record(solver, pre, post, wall, error=None, frame=None):
    try:
        meta = _context_meta()
        st = _stack()
        parent = st[-1]["run_id"] if st else None
        extra = dict(meta.get("extra") or {})
        if frame and frame["nested"]:
            from collections import Counter
            extra["nested_calls"] = dict(Counter(frame["nested"]))
        if post.get("capture_error"):
            extra["capture_error"] = post["capture_error"]
        rid = record(solver, pre.get("config"), post.get("outputs"), fields=post.get("fields"),
                     traces=post.get("traces"), design=pre.get("design") if meta.get("design") is None
                     else dict(params=meta["design"], solver=pre.get("design")),
                     design_id=meta.get("design_id"), status=post.get("status", "ok") if error is None else "failed",
                     error=error, wall_time=wall, tags=meta.get("tags"), grids=pre.get("grids"),
                     parent_run=parent, group=meta.get("group"), extra=extra or None,
                     data_root=meta.get("data_root"), manifest=post.get("manifest"))
        if frame is not None:
            frame["run_id"] = rid
        for c in _ctx():
            c["runs"].append(rid)
        return rid
    except Exception as e:              # noqa: BLE001
        warnings.warn(f"runstore: recording {solver} failed: {e!r}", RuntimeWarning)
        return None


def recorded(solver, config_arg=0):
    """Decorator for a user function whose argument `config_arg` (index or name) is its config:
    records (config, returned outputs) when recording is on. For solver classes use `hook`."""
    def deco(fn):
        @adapter(solver)
        class _A(GenericAdapter):
            def pre(self, args, kwargs):
                cfg = kwargs.get(config_arg) if isinstance(config_arg, str) else (
                    args[config_arg] if len(args) > config_arg else None)
                return dict(config=dict(config=cfg, args=[a for i, a in enumerate(args) if i != config_arg],
                                        kwargs={k: v for k, v in kwargs.items() if k != config_arg}))
        return hook(solver)(fn)
    return deco


# ---------------------------------------------------------------------------
# adapters for StoneLab's entry points
# ---------------------------------------------------------------------------

def _grid_arrays(obj, dims, prefix, out, skip=()):
    """Array attributes of `obj` whose every axis is a grid size (nr, nr+1, nz, nz+1) or a small
    component count (<= 16): the solver state, without matrices, parcel lists or factorizations."""
    ok = set(dims)
    for k, v in vars(obj).items():
        if k in skip or k.startswith("__"):
            continue
        if isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and v.ndim >= 1:
            if any(s in ok for s in v.shape) and all(s in ok or s <= 16 for s in v.shape) and v.size > 16:
                key = f"{prefix}{k.lstrip('_')}"
                out[key if key not in out else f"{prefix}{k}"] = v.copy()
        elif isinstance(v, (list, tuple)) and v and all(isinstance(x, np.ndarray) for x in v):
            shapes = {x.shape for x in v}
            if len(shapes) == 1:
                sh = next(iter(shapes))
                if any(s in ok for s in sh) and all(s in ok or s <= 16 for s in sh) and len(v) <= 16:
                    out[f"{prefix}{k.lstrip('_')}"] = np.stack(v)


def _dict_grid_arrays(d, dims, prefix, out):
    ok = set(dims)
    for k, v in (d or {}).items():
        if isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and v.ndim >= 1 and v.size > 16 \
                and any(s in ok for s in v.shape) and all(s in ok or s <= 16 for s in v.shape):
            out[f"{prefix}{k}"] = v.copy()


def _state_sha(obj, names):
    h = hashlib.sha256()
    for n in names:
        v = getattr(obj, n, None)
        if isinstance(v, np.ndarray):
            h.update(n.encode())
            h.update(array_sha(v).encode())
        elif isinstance(v, dict):
            for k in sorted(v):
                if isinstance(v[k], np.ndarray):
                    h.update(f"{n}/{k}".encode())
                    h.update(array_sha(v[k]).encode())
    return h.hexdigest()[:24]


_SPRAY_STATE = ("u", "v", "p", "nut", "T", "w", "l", "h", "N", "M", "src", "film_state", "_dep_m", "_dep_E",
                "_u_star", "_load_b")


def _convergence_status(diag):
    cv = (diag or {}).get("convergence") or {}
    s = cv.get("status")
    if s is None:
        return "ok" if (diag or {}).get("converged", True) else "not_converged", None
    return ("oscillating" if s == "oscillating" else "ok"), s


def _list_traces(prefix, lst, out):
    """A list of scalars -> one trace; a list of flat dicts -> one trace per scalar key."""
    if not isinstance(lst, (list, tuple)) or not lst:
        return
    if all(isinstance(x, (int, float, np.integer, np.floating, bool)) for x in lst):
        out[prefix] = np.asarray(lst, float)
    elif all(isinstance(x, dict) for x in lst):
        keys = {k for x in lst for k, v in x.items() if isinstance(v, (int, float, np.integer, np.floating, bool))}
        for k in sorted(keys):
            out[f"{prefix}/{k}"] = np.array([float(x.get(k)) if isinstance(x.get(k), (int, float, np.integer,
                                             np.floating, bool)) else np.nan for x in lst])


class _TubeAdapter:
    """SprayCFD.solve / solve_transient and SprayTower.solve (methods: args[0] is the solver)."""

    def pre(self, args, kwargs):
        s = args[0]
        design = dict(R=s.R, L_spray=s.Ls, L_total=s.L, inlet=s.inlet, injectors=list(s.inj))
        cfg = dict(cfg=s.cfg, R=s.R, L_spray=s.Ls, L_total=s.L, inlet=s.inlet, injectors=list(s.inj),
                   call=dict(method=getattr(self, "method", "solve"),
                             kwargs={k: v for k, v in kwargs.items() if k != "verbose"}),
                   initial_state_sha=_state_sha(s, _SPRAY_STATE))
        return dict(config=describe(cfg), design=describe(design), grids={"tube": (s.nr, s.nz)})

    def post(self, args, kwargs, res, pre):
        s = args[0]
        nr, nz = s.nr, s.nz
        dims = (nr, nr + 1, nz, nz + 1)
        f = {"grid/tube/rf": s.rf, "grid/tube/zf": s.zf, "grid/tube/rc": s.rc, "grid/tube/zc": s.zc}
        _grid_arrays(s, dims, "state/", f, skip=("rf", "zf", "rc", "zc", "_last_state"))
        if isinstance(getattr(s, "src", None), dict):
            _dict_grid_arrays(s.src, dims, "src/", f)
        if isinstance(getattr(s, "film_state", None), dict):
            _dict_grid_arrays(s.film_state, dims, "film/", f)
        sst = getattr(s, "_sst", None)
        if sst is not None:
            for k in ("k", "w"):
                if isinstance(getattr(sst, k, None), np.ndarray):
                    f["sst/" + ("omega" if k == "w" else k)] = sst.__dict__[k].copy()
        if getattr(s, "src", None) is not None and "rhoq" in s.src and hasattr(s, "gauss_field"):
            f["derived/E_r_face"] = s.gauss_field(s.src["rhoq"])      # spray space-charge field, r-faces
        rf_ = {}
        _dict_grid_arrays(getattr(res, "fields", None) or {}, dims, "", rf_)
        for k, v in rf_.items():      # the result's own fields, unless they are the state arrays again
            st_ = f.get("state/" + k)
            if st_ is None or st_.shape != v.shape or not np.array_equal(st_, v):
                f["result/" + k] = v
        diag = dict(res.diag or {})
        traces = {}
        cv = dict(diag.get("convergence") or {})
        for k, v in (cv.pop("history", None) or {}).items():
            _list_traces(f"convergence/{k}", v, traces)
        _list_traces("w_out", diag.pop("history", None), traces)
        tr = diag.get("transient")
        if isinstance(tr, dict) and isinstance(tr.get("series"), dict):
            tr = dict(tr)
            for k, v in tr.pop("series").items():
                _list_traces(f"transient/{k}", list(v), traces)
            diag["transient"] = tr
        diag["convergence"] = cv
        hand = getattr(res, "handoff", None) or {}
        hf = {}
        houts = jsonable({k: v for k, v in hand.items() if k not in ("rc", "rf")}, hf, "handoff")
        f.update({k: v for k, v in hf.items()})
        status, conv = _convergence_status(diag)
        if not getattr(res, "ok", True):
            status = "failed"
        outs = dict(outlet=res.outlet, fates=res.fates, diag=diag, handoff=houts, convergence_status=conv)
        big = {}
        outs = jsonable(outs, big, "out")
        f.update(big)
        return dict(outputs=outs, fields=f, traces=traces, status=status)


@adapter("solver3d")
class _Solver3D:
    """stonelab.solver3d.run_solver3d(config, out_dir, ...): the 3-D WebGPU gas solver, run as a Node
    subprocess. The config is the user's JSON (the resolved one, with every default, is stored under
    outputs.resolved_config); fields keep the runner's run-store names (grid/cart, state/, stats/)."""

    def pre(self, args, kwargs):
        cfg = kwargs.get("config", args[0] if args else None)
        g = (cfg or {}).get("grid", {})
        return dict(config=describe(dict(config=cfg, gpu=str(kwargs.get("gpu", "auto")))),
                    grids={"cart": (g.get("nz"), g.get("ny"), g.get("nx")), "plane": (g.get("ny"), g.get("nx"))})

    def post(self, args, kwargs, run, pre):
        outs = dict(run.outputs)
        series = outs.pop("series", {}) or {}
        manifest = outs.pop("fieldManifest", None) or {}
        outs["resolved_config"] = run.config
        for k in ("grid/cart/x", "grid/cart/y", "grid/cart/z", "grid/cart/xf", "grid/cart/yf", "grid/cart/zf",
                  "grid/plane/x", "grid/plane/y"):
            manifest.setdefault(k, {"grid": k.split("/")[1], "loc": "coord"})
        traces = {f"series/{k}": np.asarray([np.nan if x is None else x for x in v], float)
                  for k, v in series.items() if isinstance(v, list)}
        status = {"completed": "ok"}.get(outs.get("status"), "failed" if "diverged" in str(outs.get("status")) else "not_converged")
        return dict(outputs=outs, fields=dict(run.fields), traces=traces, status=status, manifest=manifest)


@adapter("spray_cfd")
class _SprayCFD(_TubeAdapter):
    method = "solve"


@adapter("spray_cfd.transient")
class _SprayCFDTransient(_TubeAdapter):
    method = "solve_transient"


@adapter("spray_tower")
class _SprayTower(_TubeAdapter):
    method = "solve"


def _es_desc(es):
    return dict(grid=es.g, conductors=list(es.conductors),
                wall_potential=getattr(es, "wall_potential", None), __class__=_qualname(es))


def _es_fields(es, f, name="axi"):
    g = es.g
    f[f"grid/{name}/rf"], f[f"grid/{name}/zf"] = g.r_faces, g.z_faces
    f[f"grid/{name}/rc"], f[f"grid/{name}/zc"] = g.rc, g.zc
    if getattr(es, "solid", None) is not None:
        f[f"grid/{name}/solid"] = np.asarray(es.solid)
    return {name: (g.nr, g.nz)}


def _bind(fn, args, kwargs):
    import inspect
    b = inspect.signature(fn).bind(*args, **kwargs)
    b.apply_defaults()          # every argument, defaults included
    return dict(b.arguments)


class _FnAdapter:
    """Module-level function entry points: config = every bound argument (arrays -> input fields)."""
    fn_path = None
    skip = ("verbose",)

    def _fn(self):
        mod, name = self.fn_path.rsplit(".", 1)
        import importlib
        f = getattr(importlib.import_module(mod), name)
        return getattr(f, "__wrapped__", f)

    def pre(self, args, kwargs):
        a = _bind(self._fn(), args, kwargs)
        kw = a.pop("kw", None) or a.pop("kwargs", None)
        if kw:
            a.update(kw)
        for k in self.skip:
            a.pop(k, None)
        es = a.pop("es", None)
        cfg = dict(a)
        grids = {}
        if es is not None:
            cfg["es"] = _es_desc(es)
            grids = {"axi": (es.g.nr, es.g.nz)}
        inp = {}
        desc = describe(cfg, inp, "input")
        return dict(config=desc, grids=grids, es=es, input_fields=inp)


@adapter("ehd.solve_corona")
class _Corona(_FnAdapter):
    fn_path = "stonelab.ehd.solve_corona"

    def post(self, args, kwargs, sol, pre):
        f = dict(pre["input_fields"])
        if pre["es"] is not None:
            _es_fields(pre["es"], f)
        for k in ("phi", "rho_ion", "E_r", "E_z", "surface_field_ratio"):
            f[k] = np.asarray(getattr(sol, k))
        traces = {}
        _list_traces("history", sol.history, traces)
        outs = dict(current_emitted=sol.current_emitted, current_wall=sol.current_wall,
                    current_ends=sol.current_ends, current_to_particles=sol.current_to_particles,
                    iterations=sol.iterations, converged=sol.converged,
                    surface_field_ratio_max=float(np.max(sol.surface_field_ratio)) if np.size(sol.surface_field_ratio) else None)
        return dict(outputs=outs, fields=f, traces=traces, status="ok" if sol.converged else "not_converged")


@adapter("ehd_flow.solve_cell_flow")
class _CellFlow(_FnAdapter):
    fn_path = "stonelab.ehd_flow.solve_cell_flow"

    def post(self, args, kwargs, fl, pre):
        f = dict(pre["input_fields"])
        if pre["es"] is not None:
            _es_fields(pre["es"], f)
        for k in ("ur", "uz", "u_face", "v_face", "p", "nut", "k", "omega"):
            v = getattr(fl, k, None)
            if v is not None:
                f[k] = np.asarray(v)
        traces = {}
        _list_traces("residuals", list(fl.residuals or []), traces)
        _list_traces("history", fl.history or [], traces)
        outs = dict(G=fl.G, U_bulk=fl.U_bulk, converged=fl.converged, turbulence=fl.turbulence,
                    n_residuals=len(fl.residuals or []),
                    final_residual=(fl.residuals[-1] if fl.residuals and np.isscalar(fl.residuals[-1]) else None))
        return dict(outputs=jsonable(outs), fields=f, traces=traces, status="ok" if fl.converged else "not_converged")


@adapter("ehd_flow.solve_cell_flow_coupled")
class _CellFlowCoupled(_CellFlow):
    fn_path = "stonelab.ehd_flow.solve_cell_flow_coupled"


@adapter("ehd_particles.march_section")
class _March(_FnAdapter):
    fn_path = "stonelab.ehd_particles.march_section"

    def pre(self, args, kwargs):
        p = super().pre(args, kwargs)
        sec = _bind(self._fn(), args, kwargs).get("sec")
        p["sec"] = sec
        p["design"] = describe(sec)
        return p

    def post(self, args, kwargs, r, pre):
        f = dict(pre["input_fields"])
        grids = {}
        nm = r.no_mist
        if nm is not None:
            for k in ("phi", "rho_ion", "E_r", "E_z"):
                f[f"no_mist/{k}"] = np.asarray(getattr(nm, k))
            try:   # the section's grid: the same faces sec.build() makes (no LU factorization)
                sec = pre["sec"]
                from .ehd import graded_faces
                re_ = sec.disc_thickness / 2
                hf = re_ / sec.edge_cells
                rd, s_ = sec.disc_radius, sec.spacing
                rf = graded_faces(0.0, sec.R, [rd - re_, rd, rd + re_], hf, sec.h_coarse, growth=sec.growth)
                zf = graded_faces(0.0, s_, [s_ / 2 - re_, s_ / 2, s_ / 2 + re_], hf, sec.h_coarse, growth=sec.growth)
                if (len(rf) - 1, len(zf) - 1) == np.shape(nm.phi):
                    f["grid/axi/rf"], f["grid/axi/zf"] = rf, zf
                    f["grid/axi/rc"], f["grid/axi/zc"] = 0.5 * (rf[1:] + rf[:-1]), 0.5 * (zf[1:] + zf[:-1])
            except Exception:       # noqa: BLE001
                pass
            grids["axi"] = tuple(np.shape(nm.phi))
        traces = {}
        per = [{k: v for k, v in q.items() if k not in ("wall", "scan")} for q in (r.periods or [])]
        _list_traces("period", per, traces)
        traces["period/current_per_period"] = np.asarray(r.current_per_period, float)
        traces["period/wall_field_kV_cm"] = np.asarray(r.wall_field_kV_cm, float)
        if r.periods:
            f["period/wall_number"] = np.array([np.asarray(q.get("wall"), float) for q in r.periods])
        outs = dict(collected_frac=r.collected_frac, emitter_frac=r.emitter_frac, escaped_frac=r.escaped_frac,
                    current_no_mist=r.current_no_mist, exit_charge=r.exit_charge, fell_back_frac=r.fell_back_frac,
                    cell_G=r.cell_G, current_total=float(np.sum(r.current_per_period)),
                    n_periods_run=len(r.periods or []))
        pre["grids"] = grids
        big = {}
        outs = jsonable(outs, big, "out")
        f.update(big)
        return dict(outputs=outs, fields=f, traces=traces, status="ok")


# ---------------------------------------------------------------------------
# dataset export (surrogate training)
# ---------------------------------------------------------------------------

def training_table(rows=None, numeric=True, sections=("inputs", "design", "outputs"), data_root=None, **query_kw):
    """One row per run: flattened inputs (+ design parameters) and scalar outputs, as a pandas
    DataFrame (or {column: array} without pandas). `rows` = index rows (default: query(**query_kw)).
    numeric=True keeps numeric/bool columns plus the identifying ones (run_id, solver, design_id, ...)."""
    rows = query(data_root=data_root, **query_kw) if rows is None else rows
    t = to_frame(rows, sections)
    keep_always = {"run_id", "solver", "design_id", "status", "source", "timestamp", "sha", "wall_time_s",
                   "has_fields"}
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is not None and isinstance(t, pd.DataFrame):
        if not numeric:
            return t
        cols = [c for c in t.columns if c in keep_always
                or pd.api.types.is_numeric_dtype(t[c]) or pd.api.types.is_bool_dtype(t[c])]
        return t[cols]
    if numeric:
        def num(v):
            return v is None or isinstance(v, (int, float, bool, np.integer, np.floating))
        t = {c: v for c, v in t.items() if c in keep_always or all(num(x) for x in v)}
    return t


def _coords(fields, grid, loc):
    g = f"grid/{grid}/"
    if loc in ("cell3d", "xface", "yface", "zface") and (g + "x") in fields:   # solver3d: (x, y, z) points
        x, y, z = (fields.get(g + a) for a in ("x", "y", "z"))
        xf, yf, zf = (fields.get(g + a) for a in ("xf", "yf", "zf"))
        return (xf if loc == "xface" else x, yf if loc == "yface" else y, zf if loc == "zface" else z)
    if loc == "cell2d":
        return fields.get(g + "x"), fields.get(g + "y")
    rc, zc = fields.get(g + "rc"), fields.get(g + "zc")
    rf, zf = fields.get(g + "rf"), fields.get(g + "zf")
    if loc == "zface":
        return rc, zf
    if loc == "rface":
        return rf, zc
    return rc, zc


def _resample2(a, r, z, r_new, z_new):
    """Separable linear interpolation of a (..., nr, nz) array onto (r_new, z_new)."""
    a = np.asarray(a, float)
    lead = a.shape[:-2]
    a2 = a.reshape(-1, a.shape[-2], a.shape[-1])
    out = np.empty((a2.shape[0], len(r_new), len(z_new)))
    for c in range(a2.shape[0]):
        tz = np.array([np.interp(z_new, z, row) for row in a2[c]])          # (nr, nz_new)
        out[c] = np.array([np.interp(r_new, r, col) for col in tz.T]).T      # (nr_new, nz_new)
    return out.reshape(*lead, len(r_new), len(z_new))


def field_runs(rows=None, names=None, data_root=None, **query_kw):
    """Iterate runs that have fields: yields dict(run_id, solver, design_id, grids, manifest, fields,
    coords) with each field on its NATIVE grid and `coords[name] = (r, z)` the coordinates of its
    own location (cell centres or faces) -- grids vary between runs, so coordinates travel with the
    field. names: field names to load (default all)."""
    rows = query(has_fields=True, data_root=data_root, **query_kw) if rows is None else rows
    for row in rows:
        if not row.get("has_fields"):
            continue
        run = load(row["run_id"], data_root)
        f = run.fields()
        man = (run.record.get("fields") or {}).get("manifest", {})
        sel = names or [k for k in f if not k.startswith("grid/")]
        out, coords = {}, {}
        for k in sel:
            if k not in f:
                continue
            out[k] = f[k]
            m = man.get(k, {})
            if m.get("grid"):
                coords[k] = _coords(f, m["grid"], m.get("loc"))
        yield dict(run_id=row["run_id"], solver=row["solver"], design_id=row.get("design_id"),
                   grids=(run.record.get("fields") or {}).get("grids"), manifest=man, fields=out, coords=coords,
                   grid_arrays={k: v for k, v in f.items() if k.startswith("grid/")})


def field_tensor(rows=None, names=("state/T", "state/w"), shape=(32, 128), normalize=True, data_root=None,
                 **query_kw):
    """Stack fields of many runs into one tensor (N, C, H, W) on a common normalized grid: each run's
    fields are linearly resampled from their native coordinates onto H x W points uniform in
    r / r_max and z / z_max (normalize=True; else in absolute r, z over the union extent).
    Component fields (e.g. mist bins (k, nr, nz)) expand into k channels. Returns
    (X, run_ids, channel_names, (r01, z01)). Runs missing a requested field are skipped."""
    H, W = shape
    r01, z01 = (np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W
    X, ids, chans = [], [], None
    for fr in field_runs(rows, list(names), data_root=data_root, **query_kw):
        if any(n not in fr["fields"] or n not in fr["coords"] for n in names):
            continue
        layers, cn = [], []
        for n in names:
            r, z = fr["coords"][n]
            if r is None or z is None:
                break
            a = fr["fields"][n]
            rmax = fr["grid_arrays"].get(f"grid/{fr['manifest'][n]['grid']}/rf", r)[-1] if normalize else 1.0
            zmax = fr["grid_arrays"].get(f"grid/{fr['manifest'][n]['grid']}/zf", z)[-1] if normalize else 1.0
            res = _resample2(a, np.asarray(r) / rmax, np.asarray(z) / zmax, r01, z01)
            res = res.reshape(-1, H, W)
            layers.append(res)
            cn += [n] if res.shape[0] == 1 else [f"{n}[{i}]" for i in range(res.shape[0])]
        else:
            if chans is None:
                chans = cn
            if cn != chans:
                continue
            X.append(np.concatenate(layers))
            ids.append(fr["run_id"])
    X = np.stack(X) if X else np.zeros((0, len(chans or names), H, W))
    return X, ids, chans or list(names), (r01, z01)
