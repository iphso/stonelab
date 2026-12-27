#!/usr/bin/env python3
"""TCV-X21 kinetic parameter scan by continuation: training data for a learned warm start.

Sobol points in (P_sep, n_sep, D, chi, recycling), log-spaced except recycling. Each point is solved with
edge-sol2d.ts started from the nearest already-converged state (distance in the normalised box), first plasma step at
STEADYDT (WARMDT0) and RELAX 0.8 -- converged neighbours are near enough for both (2026-12-12: P x1.2 from pbBf2 in
6 outer iterations, state equal to the cold-started reference to the outer tolerance). A point that fails is retried
once with the defaults (dt0 march, RELAX 0.5). Only states whose output says converged (ledger closed, no failing row)
enter index.jsonl as ok.

  python3 scripts/exhaust/tcv-scan.py OUTDIR [--n 64] [--workers 4] [--seed 0] [--base pbBf2.json]

Resumable: points already in OUTDIR/index.jsonl are skipped; their states are neighbours for the rest.
"""
import argparse, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
PHYS = HERE.parent.parent
NODE20 = os.environ.get("NODE_BIN") or os.path.dirname(shutil.which("node") or "/usr/bin/node")  # the directory of the Node to run

# name, env var, lo, hi, log-spaced
BOX = [("P", "P", 0.08, 0.32, True), ("nsep", "NSEP", 0.04, 0.10, True), ("D", "D", 0.1, 0.4, True),
       ("chi", "CHI", 0.5, 2.0, True), ("recyc", "RECYC", 0.97, 0.995, False)]


def unit(p):
    return np.array([(np.log(p[k] / lo) / np.log(hi / lo)) if lg else (p[k] - lo) / (hi - lo) for k, _, lo, hi, lg in BOX])


def from_unit(x):
    return {k: float(lo * (hi / lo) ** v if lg else lo + (hi - lo) * v) for (k, _, lo, hi, lg), v in zip(BOX, x)}


def params_of(run):
    e = json.load(open(run))["env"]
    return {"P": e["Psep"] / 1e6, "nsep": e["nsep"] / 1e20, "D": e["D"], "chi": e["chiE"], "recyc": e.get("recycling", 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default=str(Path.home() / "Projects/stonelab-runs/exhaust-tcv-kinetic/pbBf2.json"))
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    idx = out / "index.jsonl"

    pts = [from_unit(x) for x in qmc.Sobol(len(BOX), scramble=True, seed=a.seed).random(a.n)]
    done = {}  # id -> record
    if idx.exists():
        for line in idx.read_text().splitlines():
            r = json.loads(line); done[r["id"]] = r
    states = [(unit(params_of(a.base)), a.base)] + [(unit(r["params"]), r["file"]) for r in done.values() if r["ok"]]
    todo = [i for i in range(len(pts)) if f"s{i:03d}" not in done]
    lock = threading.Lock()
    envbase = dict(os.environ, PATH=f"{NODE20}:{os.environ['PATH']}")

    def pick():
        # The pending point nearest to any converged state (keeps every continuation short).
        with lock:
            if not todo: return None
            S = np.array([s for s, _ in states])
            best = min(todo, key=lambda i: np.min(np.linalg.norm(S - unit(pts[i]), axis=1)))
            todo.remove(best)
            d = np.linalg.norm(S - unit(pts[best]), axis=1)
            return best, states[int(np.argmin(d))][1], float(d.min())

    def run(i, start, fast):
        name = f"s{i:03d}" + ("" if fast else "-r")
        env = dict(envbase, START=start, ITER="40", **{v: f"{pts[i][k]:.6g}" for k, v, *_ in BOX})
        if fast: env.update(WARMDT0="1e3", RELAX="0.8")
        t0 = time.time()
        with open(out / f"{name}.log", "w") as log:
            rc = subprocess.run(["npx", "tsx", "scripts/exhaust/edge-sol2d.ts", str(out / f"{name}.json")], cwd=PHYS, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        wall = time.time() - t0
        ok, iters = False, None
        try:
            j = json.load(open(out / f"{name}.json"))
            ok = rc == 0 and bool(j["converged"]) and not j.get("failing")
            iters = j["iteration"] - json.load(open(start))["checkpoint"]["iteration"] if "checkpoint" in json.load(open(start)) else None
        except Exception:
            pass
        return name, ok, wall, iters

    def worker():
        while (job := pick()) is not None:
            i, start, dist = job
            name, ok, wall, iters = run(i, start, True)
            tries = [{"fast": True, "wall": wall, "iters": iters, "ok": ok}]
            if not ok:
                name, ok, wall, iters = run(i, start, False)
                tries.append({"fast": False, "wall": wall, "iters": iters, "ok": ok})
            rec = {"id": f"s{i:03d}", "params": pts[i], "start": start, "dist": dist, "file": str(out / f"{name}.json"), "ok": ok, "tries": tries}
            with lock:
                with open(idx, "a") as f: f.write(json.dumps(rec) + "\n")
                if ok: states.append((unit(pts[i]), rec["file"]))
            print(f"{rec['id']} ok={ok} dist={dist:.2f} " + " ".join(f"{t['wall']:.0f}s/{t['iters']}it" for t in tries) + " " + " ".join(f"{k}={v:.3g}" for k, v in pts[i].items()), flush=True)

    th = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in th: t.start()
    for t in th: t.join()


if __name__ == "__main__":
    sys.exit(main())
