# Run store

`stonelab.runstore` keeps a durable record of every expensive run: inputs, provenance, scalar
outputs, the solved fields on their grid and the convergence traces. Its goal is training data for
field-level and joint neural surrogates across the spray CFD, the corona/EHD solvers, the fast tier
and the coming 3D GPU solver. It uses numpy and the stdlib only; pandas is optional.

## Turning it on

```python
from stonelab import runstore
with runstore.recording(design_id="tower-d300-u2", tags=["sweep7"]):   # one line, any caller
    res = cfd.solve()                     # recorded; returns exactly what it would have
```

Setting `STONELAB_RECORD=1` records every hooked entry point with no code change. Use `=all` to
record nested hooked calls too, such as each corona solve inside a `march_section`, each linked to
its parent by `parent_run`. `STONELAB_DESIGN_ID` and `STONELAB_RUN_TAGS` attach metadata when
`recording()` can't be used, as in a subprocess sweep. Every run recorded inside one `recording()`
block shares a `group` id, so the spray stage and the corona stage of one pipeline evaluation can be
joined.

Hooked entry points. Each one adds a single `@runstore.hook(...)` line in its file, with the adapter
kept in `runstore.py`:

| solver name | entry point |
|---|---|
| `spray_cfd`, `spray_cfd.transient` | `SprayCFD.solve`, `SprayCFD.solve_transient` |
| `spray_tower` | `SprayTower.solve` (fast tier) |
| `ehd.solve_corona` | `ehd.solve_corona` |
| `ehd_flow.solve_cell_flow[_coupled]` | `ehd_flow.solve_cell_flow`, `solve_cell_flow_coupled` |
| `ehd_particles.march_section` | `ehd_particles.march_section` |

Other code can call `runstore.record(solver, config, outputs, fields=..., traces=...)` directly, or
decorate a function with `@runstore.recorded("name")`.

Recording is read-only. It reads the arguments before the call and the returned state after it, it
uses no randomness, and a failure inside the recorder raises a warning instead of an exception.
`tests/test_runstore.py` checks that a spray_cfd solve is bitwise identical with recording on and off.
A solver exception is recorded with `status="failed"` and the traceback, then re-raised.

## Layout

The data root is `$STONELAB_RUNS`, which must be set. Keep it outside the repo.

```
index.jsonl                     one line per run: id, solver, sha, status, design_id, group, tags,
                                flat scalar inputs / design / outputs (queries never open records)
runs/<id[:2]>/<id>/record.json  full record
runs/<id[:2]>/<id>/fields.npz   fields + grid coordinates (np.savez_compressed, float64 as solved)
runs/<id[:2]>/<id>/traces.npz   per-iteration traces (outer-loop w_out, dp, Fz, ...; transient series)
```

Each `record.json` holds:

- `run_id`: sha256 of the solver, the canonical inputs and the code key (the StoneLab sha plus a
  hash of `git diff HEAD` when the tree is dirty, and the same for wasm-compute-kit). It is
  deterministic: the same solve on the same code gets the same id and is stored once.
- `solver_version` / `code`: git sha, branch, dirty flag, the wck path, sha and version, and the
  python, numpy and scipy versions.
- `timestamp`, `host`, `wall_time_s`, `threads` (`WCK_THREADS`, `OMP_*`, CPU affinity).
- `config`: every field of every dataclass, defaults included, so a later change to a default can't
  make an old run ambiguous. Callables such as the emitter SDFs are stored with their closure
  values. Arrays with more than 32 elements are stored by content hash, and the array itself goes
  into `fields.npz` as `input/...`.
- `design`, `design_id`, `parent_run`, `group`, `tags`, `source` (`live` or `backfill:*`).
- `outputs`: scalars, small arrays and the nested outlet, fates and diag dicts. Larger arrays move
  into the fields as `out/...`.
- `status`: one of `ok`, `failed`, `oscillating` or `not_converged`, plus `error`. Spray runs also
  keep the raw `convergence_status` (`converged`, `noise_floor`, `drifting`, `oscillating` or
  `unsteady_averaged`).
- `fields.manifest`: for each field, its shape, dtype, `grid` and `loc` (`cell`, `zface`, `rface`,
  `z` or `r`), and any leading component axes such as mist bins or fates.

Spray fields are the full solver state: `state/{u,v,p,nut,T,w,l,h,N,M,...}`, the coupling sources
`src/*`, the film `film/*`, `sst/{k,omega}`, the spray space-charge field `derived/E_r_face` and the
corona handoff `handoff/*`. Arrays are kept only when every axis is a grid size or a small component
count, so the dense coupling matrix and parcel lists are left out. EHD fields are `phi`, `rho_ion`,
`E_r`, `E_z`, the input space charge and loss rate, and the cell-flow velocities, `p`, `nut` and
`k`/`omega`.

Writes are atomic and safe under many concurrent processes. A run directory is built under
`tmp/` and renamed into place; when two writers produce the same id, the second rename fails and
that copy is dropped. Each index line is a single `write()` on an `O_APPEND` descriptor under
`flock`. If a process crashes between the rename and the append, `runstore.reindex()` rebuilds the
index from the run directories.

## Query and dataset

```python
rows = runstore.query(solver="spray_cfd", design_id="tower-*", status="ok",
                      since="2026-10-20", cfg__turbulence="sst")          # flat keys, dots as "__"
run = runstore.load(rows[0]["run_id"]); run.record; run.fields(); run.traces()
df = runstore.training_table(solver="spray_cfd")                    # inputs + design + outputs
for r in runstore.field_runs(solver="spray_cfd"): r["fields"], r["coords"]   # native grids
X, ids, channels, (r01, z01) = runstore.field_tensor(names=("state/T", "state/w", "state/N"),
                                                     shape=(32, 128))   # (N, C, H, W), resampled
```

Grids differ from run to run (nr, dz, grading, tube length), so a field is never stored without its
grid. Each grid is saved as `grid/<name>/{rf,zf,rc,zc}`, plus `solid` for EHD, and the manifest maps
every field to a grid and a location on it. `field_runs` returns fields on their native grid with
the matching coordinates, which suits point-cloud or neural-operator models. `field_tensor`
resamples onto a common normalized grid (r/R, z/L) for CNN-style models.

**The coming 3D solver** fits the same scheme. It records as a new solver name, such as
`solver3d`, through the same `hook` and an adapter. Its grid goes in as `grid/<name>/{x,y,z}`, with
face coordinates for a structured or staggered grid, or `grid/<name>/{points,cells}` for an
unstructured one. Its manifest uses locations like `cell3d`, `xface`, `yface` and `zface`. Nothing
assumes a 2-D axisymmetric layout except `field_tensor`'s resampler. A joint surrogate therefore
trains on `(config, design, grid coords) -> field` across all solvers, using `design_id`/`group` to
pair the tiers of the same design. A 3D run of a tube design is joined to its axisymmetric
counterpart by `design_id`.

## Backfill

`runstore.record(..., source="backfill:<kind>")` ingests results that exist only as logs, from
older runs or other tools. A backfill script belongs with the project whose logs it reads, not in
StoneLab. Make its run ids a hash of source file, line and content, so running it again does
nothing. Backfilled records have `source: backfill:*`, usually no fields, the log's mtime as their
timestamp and the code version `"unknown"`; an inferred StoneLab commit, if any, goes in
`inferred_sha` as a hint only.
