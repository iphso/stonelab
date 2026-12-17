# python3 scripts/crack_surrogate.py DIR [--epochs 60] [--folds 6] [--beads] [--prev]
# Can a small 3D U-Net predict where the printed part cracks (the judge's crack map, loop.ts crackMap) from the static
# physics the loop already has (crack-features.test.ts: shape, pads, clamps, load, TopoOpt crack index, stress, bead
# field)? Cross-validated by case: no case is in both train and test. Scored per test map against
#   index      the optimizer's own crack index, spread like crackMap (what a surrogate must beat to be worth having)
#   previous   the real crack map of the round before in the same loop (what the loop uses now: it reinforces where the
#              last print cracked, so this is the map the next shape is designed against)
#   ceiling    (separately, --repro) the same shape judged twice with sub-degree bead changes
# Metrics: Pearson r over the map, overlap of the hottest 5 % of cells (Jaccard), distance between the hottest cells.
import argparse, glob, json, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

NX, NY, NZ, H = 80, 40, 12, 1.25
N = NX * NY * NZ
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--folds", type=int, default=6)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--repro", action="store_true"); ap.add_argument("--save", default=""); ap.add_argument("--prev", action="store_true"); ap.add_argument("--train-cases", type=int, default=0); ap.add_argument("--beads", action="store_true")
# --prev: also the round before's real map (the loop has it). --train-cases: learning curve. --beads: the printed beads (crack-beads.test.ts).
A = ap.parse_args(); torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

def spread(m, s=2):  # crackMap's own dilation: max over a ball of w * m, w = 1 - dist / (s + 1)
    o = np.zeros_like(m)
    for z in range(-s, s + 1):
        for y in range(-s, s + 1):
            for x in range(-s, s + 1):
                w = 1 - np.sqrt(x * x + y * y + z * z) / (s + 1)
                if w <= 0: continue
                sh = np.zeros_like(m)
                src = m[max(0, z):NZ + min(0, z), max(0, y):NY + min(0, y), max(0, x):NX + min(0, x)]
                sh[max(0, -z):NZ + min(0, -z), max(0, -y):NY + min(0, -y), max(0, -x):NX + min(0, -x)] = src
                o = np.maximum(o, w * sh)
    return o

def pearson(a, b): a = a.ravel() - a.mean(); b = b.ravel() - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else 0.0
def jacc(a, b, q=0.05):
    k = int(q * a.size); A_ = set(np.argsort(a.ravel())[-k:]); B_ = set(np.argsort(b.ravel())[-k:]); return len(A_ & B_) / len(A_ | B_)
def hot(a, b):
    i = np.unravel_index(np.argmax(a), a.shape); j = np.unravel_index(np.argmax(b), b.shape); return H * float(np.linalg.norm(np.subtract(i, j)))
def score(p, t): return pearson(p, t), jacc(p, t), hot(p, t)

if A.repro:  # the ceiling: every pair of judges of one shape
    out = []
    for f in sorted(glob.glob(f"{A.dir}/*-repro-cracks.f32")):
        M = np.fromfile(f, np.float32).reshape(-1, NZ, NY, NX)
        s = [score(M[i], M[j]) for i in range(len(M)) for j in range(i + 1, len(M))]; out += s
        print(f"{os.path.basename(f):28s} {len(M)} maps  r {np.mean([v[0] for v in s]):.2f}  top-5% Jaccard {np.mean([v[1] for v in s]):.2f}  hottest-cell distance median {np.median([v[2] for v in s]):.1f} mm")
    print(f"ceiling: r {np.mean([v[0] for v in out]):.2f}  Jaccard {np.mean([v[1] for v in out]):.2f}  hot {np.median([v[2] for v in out]):.1f} mm"); raise SystemExit

X, Y, G, meta, B = [], [], [], [], []
for f in sorted(glob.glob(f"{A.dir}/*-features.json")):
    cid = os.path.basename(f).split("-")[0]; J = json.load(open(f)); C = J["CH"]
    F = np.fromfile(f.replace(".json", ".f32"), np.float32).reshape(-1, C, NZ, NY, NX)
    cr = np.fromfile(f.replace("-features.json", "-cracks.f32"), np.float32).reshape(-1, NZ, NY, NX)
    if A.beads: Jb = json.load(open(f.replace("-features", "-beads"))); Fb = np.fromfile(f.replace("-features.json", "-beads.f32"), np.float32).reshape(-1, Jb["CB"], NZ, NY, NX)
    for e, r in enumerate(J["rows"]):
        X.append(F[e]); Y.append(cr[r["shape"]]); G.append(cid); meta.append(r)
        if A.beads: assert Jb["rows"][e]["shape"] == r["shape"]; B.append(Fb[e])
X, Y, G = np.stack(X), np.stack(Y), np.array(G)
# Inputs to O(1): stresses and the bead weight on a signed log, the crack index as is (1 = the static model's failure).
Xn = X.copy(); Xn[:, 6:12] = np.arcsinh(X[:, 6:12]); Xn[:, 14] = np.arcsinh(X[:, 14]); Xn[:, 5] = np.arcsinh(4 * X[:, 5])
ODD = [9, 11, 13]  # channels that change sign under y -> -y
if A.beads:  # crack-beads.test.ts: the printed beads, per design cell
    B = np.stack(B); Bn = B.copy(); Bn[:, 6] = np.log1p(B[:, 6]); Bn[:, 7] = B[:, 7] / 55; Bn[:, 8:14] = np.arcsinh(20 * B[:, 8:14])
    Xn = np.concatenate([Xn, Bn], 1); ODD.append(X.shape[1] + 4)  # sin 2θ of the printed bead
prev = {}
for e, r in enumerate(meta):
    q = [f for f, s in enumerate(meta) if G[f] == G[e] and s.get("restart") == r.get("restart") and s["n"] == r["n"] - 1]
    if q: prev[e] = q[0]
if A.prev:
    pm = np.zeros((len(Y), 2, NZ, NY, NX), np.float32)
    for e, f in prev.items(): pm[e, 0] = Y[f]; pm[e, 1] = 1
    Xn = np.concatenate([Xn, pm], 1)
print(f"{len(Y)} maps from {len(set(G))} cases; inputs {X.shape[1]} channels; mean crack value {Y.mean():.3f}, cells > 0.1: {100 * (Y > 0.1).mean():.1f} %")

def block(a, b): return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
class UNet(nn.Module):
    def __init__(s, c, w=24):
        super().__init__(); s.e1, s.e2, s.e3 = block(c, w), block(w, 2 * w), block(2 * w, 4 * w)
        s.d2, s.d1 = block(6 * w, 2 * w), block(3 * w, w); s.out = nn.Conv3d(w, 1, 1)
    def forward(s, x):  # 12x40x80 -> 6x20x40 -> 3x10x20
        a = s.e1(x); b = s.e2(Fn.max_pool3d(a, 2)); c = s.e3(Fn.max_pool3d(b, 2))
        b = s.d2(torch.cat([b, Fn.interpolate(c, scale_factor=2, mode="trilinear")], 1)); a = s.d1(torch.cat([a, Fn.interpolate(b, scale_factor=2, mode="trilinear")], 1))
        return s.out(a)[:, 0]

def mirror(x, y):  # y -> -y (the bracket is not symmetric, but the physics is: flip the field, the stresses' y-odd parts, sin 2θ)
    x = x.flip(-2).clone(); y = y.flip(-2)
    for ch in ODD: x[:, ch] = -x[:, ch]  # yz, xy shear, sin 2θ (field and printed)
    return x, y

cases = np.array(sorted(set(G), key=lambda s: int(s[1:]))); rng = np.random.default_rng(A.seed); rng.shuffle(cases)
folds = np.array_split(cases, A.folds); P = np.zeros_like(Y)
for fi, test in enumerate(folds):
    te = np.isin(G, test); tr = ~te
    if A.train_cases: keep = rng.permutation(sorted(set(G[tr])))[:A.train_cases]; tr = np.isin(G, keep)
    xt, yt = torch.tensor(Xn[tr]), torch.tensor(Y[tr])
    m = UNet(Xn.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    steps = A.epochs * int(np.ceil(tr.sum() / 8)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps); k = 0
    for ep in range(A.epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 8):
            xb, yb = xt[perm[i:i + 8]].to(dev), yt[perm[i:i + 8]].to(dev)
            if torch.rand(1) < 0.5: xb, yb = mirror(xb, yb)
            loss = Fn.binary_cross_entropy_with_logits(m(xb), yb.clamp(0, 1)); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); k += 1
    m.eval()
    with torch.no_grad(): P[te] = torch.sigmoid(m(torch.tensor(Xn[te]).to(dev))).cpu().numpy()
    print(f"fold {fi}: test {','.join(test)}  last train loss {loss.item():.4f}", flush=True)

# Scores per test map, against the baselines.
idx = {}; prev = {}
for e, r in enumerate(meta):
    idx[e] = spread(X[e, 5]);
for e, r in enumerate(meta):
    q = [f for f, s in enumerate(meta) if G[f] == G[e] and s.get("restart") == r.get("restart") and s["n"] == r["n"] - 1]
    if q: prev[e] = q[0]
rows = {"surrogate": [score(P[e], Y[e]) for e in range(len(Y))], "index": [score(idx[e], Y[e]) for e in range(len(Y))]}
if A.beads: rows["print index (beads ch 12, spread)"] = [score(spread(B[e, 12]), Y[e]) for e in range(len(Y))]; rows["bead ends (spread)"] = [score(spread(B[e, 6]), Y[e]) for e in range(len(Y))]
pe = sorted(prev); rows["surrogate (rounds with a previous)"] = [score(P[e], Y[e]) for e in pe]; rows["previous map"] = [score(Y[prev[e]], Y[e]) for e in pe]
rows["mean of train maps"] = [score(Y[G != G[e]].mean(0), Y[e]) for e in range(0, len(Y), 6)]
for k, v in rows.items():
    v = np.array(v); print(f"{k:36s} n {len(v):3d}  r {v[:, 0].mean():.2f}  top-5% Jaccard {v[:, 1].mean():.2f}  hottest-cell distance median {np.median(v[:, 2]):.1f} mm")
# Does the map carry the score? Within each restart loop, rank rounds by total predicted crack (more crack at the peak, weaker?).
from scipy.stats import spearmanr
for name, M in (("real map", Y), ("predicted map", P)):
    rs = []
    for c in set(G):
        for rs_ in (2, 3):
            q = [e for e, r in enumerate(meta) if G[e] == c and r.get("restart") == rs_]
            s = [meta[e]["score"] for e in q]; v = [M[e].sum() for e in q]
            if len(q) > 3: rs.append(spearmanr(v, s)[0])
    print(f"Spearman(total {name}, score) within loops: mean {np.nanmean(rs):+.2f}")
if A.save: np.save(A.save, P)
