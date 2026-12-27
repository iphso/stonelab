#!/usr/bin/env python3
"""Learned warm start for the TCV-X21 kinetic edge model: (P_sep, n_sep, D, chi, recycling) -> converged coupled state.

The prediction is only a START: edge-sol2d.ts finishes it with the full Newton / Monte Carlo iteration and the ledger,
so the converged state is the solver's, not the model's. The model only has to land close enough for the plasma
march to begin at STEADYDT (WARMDT0=1e3) and the outer loop to need few iterations.

State (fixed graded grid, so fixed size): per tube log of the 4 positive plasma variables, asinh of n v, log pinned atom density and
temperature, asinh(v_n / 100 m/s); Sol2D phi faces; log fuel, leak, far-SOL ionisation, far decay length.
Reduced by POD (SVD of the standardised states), regressed on the unit-box parameters.

  python3 tcv-warmstart.py cv SCANDIR [SCANDIR...]                  k-fold error: nearest neighbour vs GP vs MLP
  python3 tcv-warmstart.py fit SCANDIR [...] --model m.npz [--kind gp|mlp]
  python3 tcv-warmstart.py eval --model m.npz --out DIR [--n 10 --seed 1]  held-out points: neighbour vs predicted start
  python3 tcv-warmstart.py predict --model m.npz --params P,nsep,D,chi,recyc --like any.json --out start.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module

scan = import_module("tcv-scan")
BOX, unit, params_of = scan.BOX, scan.unit, scan.params_of
NV = 1e19  # asinh scale of the parallel particle flux (m^-2 s^-1)
SCAL = ["fuel", "leak", "farIon", "farDecay"]


def encode(ck):
    U = np.array([l["u"] for l in ck["legs"]], float).reshape(len(ck["legs"]), -1, 5)
    U[:, :, [0, 2, 3, 4]] = np.log(U[:, :, [0, 2, 3, 4]]); U[:, :, 1] = np.arcsinh(U[:, :, 1] / NV)  # n v can reverse
    T = ck["coupling"]["tubes"]
    pin = np.log(np.array([t["pin"] for t in T], float)); pT = np.log(np.array([t["pinTemp"] for t in T], float))
    pV = np.arcsinh(np.array([t["pinVpar"] for t in T], float) / 100)
    return np.concatenate([U.ravel(), pin.ravel(), pT.ravel(), pV.ravel(), np.array(ck["phiFaces"], float), np.log([float(ck[k]) for k in SCAL])])


def decode(x, like):
    """like: a converged checkpoint of the same grid (structure, grid faces, wall molecules)."""
    ck = json.loads(json.dumps(like))
    nt, nc = len(ck["legs"]), len(ck["legs"][0]["sf"]) - 1
    o = 0
    def take(n):
        nonlocal o; v = x[o:o + n]; o += n; return v
    U = take(nt * nc * 5).reshape(nt, nc, 5).copy()
    U[:, :, [0, 2, 3, 4]] = np.exp(U[:, :, [0, 2, 3, 4]]); U[:, :, 1] = NV * np.sinh(U[:, :, 1]); U = U.reshape(nt, nc * 5)
    pin = np.exp(take(nt * nc)).reshape(nt, nc); pT = np.exp(take(nt * nc)).reshape(nt, nc); pV = (100 * np.sinh(take(nt * nc))).reshape(nt, nc)
    phi = take(len(ck["phiFaces"])); sc = np.exp(take(len(SCAL)))
    assert o == len(x)
    for k in range(nt):
        ck["legs"][k]["u"] = U[k].tolist()
        t = ck["coupling"]["tubes"][k]; t["pin"] = pin[k].tolist(); t["pinTemp"] = pT[k].tolist(); t["pinVpar"] = pV[k].tolist()
    ck["phiFaces"] = phi.tolist()
    for k, v in zip(SCAL, sc): ck[k] = float(v)
    return ck


def load(dirs):
    P, X, files = [], [], []
    for d in dirs:
        for line in (Path(d) / "index.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r["ok"]: continue
            j = json.load(open(r["file"]))
            P.append(unit(params_of(r["file"]))); X.append(encode(j["checkpoint"])); files.append(r["file"])
    return np.array(P), np.array(X), files


class POD:
    def __init__(self, X, k):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        _, s, Vt = np.linalg.svd((X - self.mu) / self.sd, full_matrices=False)
        self.V = Vt[:k]; self.energy = (s[:k] ** 2).sum() / (s ** 2).sum()
    def fwd(self, X): return ((X - self.mu) / self.sd) @ self.V.T
    def inv(self, Z): return Z @ self.V * self.sd + self.mu


class GP:
    def fit(self, P, Z):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
        self.zs = Z.std(0) + 1e-12
        k = C(1.0) * RBF(length_scale=np.ones(P.shape[1]), length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(1e-4, (1e-8, 1e-1))
        self.g = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=3, random_state=0).fit(P, Z / self.zs)
        return self
    def __call__(self, P): return self.g.predict(P) * self.zs


class MLP:
    """A small ensemble (data are scarce; the ensemble mean is the prediction)."""
    def fit(self, P, Z, members=5, epochs=3000):
        import torch
        self.zs = Z.std(0) + 1e-12; Pt = torch.tensor(P, dtype=torch.float32); Zt = torch.tensor(Z / self.zs, dtype=torch.float32)
        self.nets = []
        for m in range(members):
            torch.manual_seed(m)
            net = torch.nn.Sequential(torch.nn.Linear(P.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, Z.shape[1]))
            opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                opt.zero_grad(); loss = ((net(Pt) - Zt) ** 2).mean(); loss.backward(); opt.step(); sch.step()
            self.nets.append(net)
        return self
    def __call__(self, P):
        import torch
        with torch.no_grad():
            Pt = torch.tensor(P, dtype=torch.float32)
            return np.mean([n(Pt).numpy() for n in self.nets], 0) * self.zs


def model(kind, P, X, k):
    pod = POD(X, min(k, len(X) - 1))
    reg = (GP() if kind == "gp" else MLP()).fit(P, pod.fwd(X))
    return lambda Q: pod.inv(reg(Q))


def err(Xp, Xt, nt=19, nc=120):
    """RMS error in ln of each plasma variable and of the pinned atom density (relative-error scale)."""
    m = nt * nc
    U = (Xp[:, :m * 5] - Xt[:, :m * 5]).reshape(len(Xt), m, 5)
    out = {f"u{v}": float(np.sqrt((U[:, :, v] ** 2).mean())) for v in range(5)}
    out["pin"] = float(np.sqrt(((Xp[:, m * 5:m * 6] - Xt[:, m * 5:m * 6]) ** 2).mean()))
    return out


def cv(a):
    P, X, _ = load(a.dirs)
    print(f"{len(X)} converged states, {X.shape[1]} numbers each")
    rng = np.random.default_rng(0); perm = rng.permutation(len(X)); folds = np.array_split(perm, a.folds)
    res = {k: [] for k in ["nn", "gp", "mlp"]}
    for f in folds:
        tr = np.setdiff1d(perm, f)
        D = np.linalg.norm(P[f][:, None] - P[tr][None], axis=2)
        res["nn"].append(X[tr][D.argmin(1)])
        for kind in ["gp", "mlp"]: res[kind].append(model(kind, P[tr], X[tr], a.k)(P[f]))
    Xt = X[np.concatenate(folds)]
    for k, v in res.items(): print(k.ljust(4), {n: round(e, 4) for n, e in err(np.concatenate(v), Xt).items()})
    print("POD energy at k =", a.k, POD(X, a.k).energy)


def fit(a):
    P, X, files = load(a.dirs)
    pod = POD(X, min(a.k, len(X) - 1)); Z = pod.fwd(X)
    reg = (GP() if a.kind == "gp" else MLP()).fit(P, Z)
    import pickle
    pickle.dump({"pod": pod, "reg": reg, "P": P, "files": files}, open(a.model, "wb"))
    print(f"fitted {a.kind} on {len(X)} states, POD k={pod.V.shape[0]} energy {pod.energy:.6f} -> {a.model}")


def predict(a):
    import pickle
    M = pickle.load(open(a.model, "rb"))
    p = dict(zip([b[0] for b in BOX], map(float, a.params.split(","))))
    q = unit(p)[None]
    x = M["pod"].inv(M["reg"](q))[0]
    near = M["files"][int(np.linalg.norm(M["P"] - q, axis=1).argmin())]
    like = json.load(open(a.like or near))
    like["checkpoint"] = decode(x, like["checkpoint"])
    for k in ["state", "profiles", "rows", "ledger"]: like.pop(k, None)
    json.dump(like, open(a.out, "w"))
    print(f"wrote {a.out} (structure from {a.like or near})")


def evaluate(a):
    """Held-out points: nearest-neighbour start vs predicted start, same solver settings, run side by side."""
    import pickle, subprocess, threading, time
    from scipy.stats import qmc
    M = pickle.load(open(a.model, "rb")); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    pts = [scan.from_unit(x) for x in qmc.Sobol(len(BOX), scramble=True, seed=a.seed).random(a.n)]
    envbase = dict(__import__("os").environ, PATH=f"{scan.NODE20}:{__import__('os').environ['PATH']}", ITER="40", WARMDT0="1e3", RELAX="0.8")

    def run(name, start, p):
        env = dict(envbase, START=start, **{v: f"{p[k]:.6g}" for k, v, *_ in BOX})
        t0 = time.time()
        with open(out / f"{name}.log", "w") as log:
            subprocess.run(["npx", "tsx", "scripts/exhaust/edge-sol2d.ts", str(out / f"{name}.json")], cwd=scan.PHYS, env=env, stdout=log, stderr=subprocess.STDOUT)
        j = json.load(open(out / f"{name}.json"))
        res[name] = {"wall": time.time() - t0, "ok": bool(j["converged"]) and not j.get("failing"), "iters": j["iteration"] - json.load(open(start))["checkpoint"]["iteration"], "x": encode(j["checkpoint"])}

    for i, p in enumerate(pts):
        q = unit(p)[None]; near = M["files"][int(np.linalg.norm(M["P"] - q, axis=1).argmin())]
        like = json.load(open(near)); like["checkpoint"] = decode(M["pod"].inv(M["reg"](q))[0], like["checkpoint"])
        for k in ["state", "profiles", "rows", "ledger"]: like.pop(k, None)
        pred = out / f"e{i:02d}-start.json"; json.dump(like, open(pred, "w"))
        res = {}
        th = [threading.Thread(target=run, args=(f"e{i:02d}-nn", near, p)), threading.Thread(target=run, args=(f"e{i:02d}-ml", str(pred), p))]
        for t in th: t.start()
        for t in th: t.join()
        A, B = res[f"e{i:02d}-nn"], res[f"e{i:02d}-ml"]
        d = err(A["x"][None], B["x"][None])
        rec = {"i": i, "params": p, "nn": {k: A[k] for k in ("wall", "ok", "iters")}, "ml": {k: B[k] for k in ("wall", "ok", "iters")}, "stateDiff": d}
        with open(out / "eval.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"e{i:02d} nn {A['wall']:.0f}s/{A['iters']}it ok={A['ok']}  ml {B['wall']:.0f}s/{B['iters']}it ok={B['ok']}  state diff ln n {d['u0']:.1e} pin {d['pin']:.1e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cv"); c.add_argument("dirs", nargs="+"); c.add_argument("--folds", type=int, default=8); c.add_argument("--k", type=int, default=24)
    f = sp.add_parser("fit"); f.add_argument("dirs", nargs="+"); f.add_argument("--model", required=True); f.add_argument("--kind", default="gp"); f.add_argument("--k", type=int, default=24)
    p = sp.add_parser("predict"); p.add_argument("--model", required=True); p.add_argument("--params", required=True); p.add_argument("--like"); p.add_argument("--out", required=True)
    e = sp.add_parser("eval"); e.add_argument("--model", required=True); e.add_argument("--out", required=True); e.add_argument("--n", type=int, default=10); e.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); {"cv": cv, "fit": fit, "predict": predict, "eval": evaluate}[a.cmd](a)
