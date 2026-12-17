# python3 scripts/surrogate.py DIR [DIR...]   (reads <case>-family.json and <case>-shapes.f32 from family.test.ts)
# A first scoring surrogate for the print-aware loop: every streamline-printed shape judged on the fine grid at weld 0.6
# (the +S arms and the loop rounds) -> its strength over the case's base (the stiffest shape, best uniform print).
# Cross-validated by case (no case is in both train and test), against predicting the mean. Two uses are scored:
#   R2 / MAE of log(score/base) across unseen cases, and, within each unseen case, whether it ranks that case's rounds
#   (Spearman, and how far the round it picks is from the best one) -- the job the judge does in the loop.
import json, sys, glob, os
import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

NX, NY, NZ = 80, 40, 12
def case_x(k):
    d = k["dir"]; m = k.get("mounts") or [15, 85]
    return [d[0], d[1], d[2], k["pin"][0] / 100, m[0] / 100, m[1] / 100, (m[1] - m[0]) / 100]

def pool(rho):  # 80x40x12 -> 20x10 (z summed: the part is a plate, through-thickness is mostly full or empty)
    r = rho.reshape(NZ, NY, NX).mean(0)
    return r.reshape(10, 4, 20, 4).mean((1, 3)).ravel()

X, S, y, g, rnd = [], [], [], [], []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(f"{d}/*-family.json")):
        sh = f.replace("-family.json", "-shapes.f32")
        if not os.path.exists(sh): continue
        D = json.load(open(f)); k, rows = D["case"], D["rows"]
        base = next((r for r in rows if r.get("final") == "base"), None)
        if base is None: continue
        shapes = np.fromfile(sh, dtype=np.float32).reshape(-1, NX * NY * NZ)
        for r in rows:
            if r.get("plane") != 1 or "shape" not in r: continue
            X.append(case_x(k) + [r.get("walls", 2) / 2, r["n"] / 8]); S.append(pool(shapes[r["shape"]]))
            y.append(np.log(r["score"] / base["fine"][1])); g.append(k["id"]); rnd.append(r["arm"] == "loop")
X, S, y, g, rnd = map(np.array, (X, S, y, g, rnd))
print(f"{len(y)} shapes from {len(set(g))} cases; log(score/base) mean {y.mean():+.3f} sd {y.std():.3f}")

def cv(make, use_shape):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=min(8, len(set(g)))).split(X, y, g):
        A, B = X[tr], X[te]
        if use_shape:
            p = PCA(n_components=12).fit(S[tr]); A = np.hstack([A, p.transform(S[tr])]); B = np.hstack([B, p.transform(S[te])])
        pred[te] = make().fit(A, y[tr]).predict(B) if make else y[tr].mean()
    return pred

def report(name, pred):
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(); mae = np.abs(y - pred).mean()
    rho, regret = [], []
    for c in set(g):
        m = (g == c) & rnd
        if m.sum() < 3: continue
        if np.ptp(pred[m]) > 0: rho.append(spearmanr(pred[m], y[m])[0])
        regret.append(y[m].max() - y[m][np.argmax(pred[m])])
    print(f"{name:28s} R2 {r2:+.2f}  MAE {100*mae:4.1f}%  within-case Spearman {np.mean(rho) if rho else float('nan'):+.2f}  "
          f"pick regret {100*np.mean(regret):4.1f}% (random {100*np.mean([y[(g==c)&rnd].max()-y[(g==c)&rnd].mean() for c in set(g) if ((g==c)&rnd).sum()>=3]):.1f}%)")

report("mean", cv(None, False))
report("ridge, case only", cv(lambda: RidgeCV(alphas=np.logspace(-3, 3, 13)), False))
report("ridge, case + shape PCA", cv(lambda: RidgeCV(alphas=np.logspace(-3, 3, 13)), True))
report("boosted, case + shape PCA", cv(lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=5), True))
