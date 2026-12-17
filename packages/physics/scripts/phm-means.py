# Static mean force per cut of the PHM 2010 milling set (cutters with wear labels: c1, c4, c6), for wear feeding back
# into force. 6 mm 3-flute carbide ball end mill, stainless HRC52, 10400 rpm, 1555 mm/min, radial 0.125, axial 0.2 mm.
#   python3 phm-means.py <root containing c1/c1/c_1_001.csv, c1/c1_wear.csv ...> out.json
# The charge amplifiers drift, so a cut's mean is taken against the tool out of the cut: 10 ms blocks whose summed
# std is under 0.35 of the record's median are air. Air at both ends (>= 30 ms): zero is linear between the two air
# means. One end only: that end's mean (drift within a cut is under 1 N where both ends exist). The first and last
# 100 ms of contact are skipped. Also the in-cut rms about the mean. Cuts with no air or under 0.2 s of cut: dropped.
import sys, json, numpy as np, pandas as pd

B = 500  # 10 ms at 50 kHz
root, out = sys.argv[1], sys.argv[2]
rows = []
for c in (1, 4, 6):
    wear = pd.read_csv(f"{root}/c{c}/c{c}_wear.csv")
    for k in range(1, 316):
        F = pd.read_csv(f"{root}/c{c}/c{c}/c_{c}_{k:03d}.csv", header=None, usecols=[0, 1, 2]).to_numpy(float)
        s = np.array([F[i:i + B].std(0).sum() for i in range(0, len(F) - B + 1, B)]); thr = 0.35 * np.median(s)
        a0 = 0
        while a0 < len(s) and s[a0] < thr: a0 += 1
        a1 = 0
        while a1 < len(s) and s[-1 - a1] < thr: a1 += 1
        i0, i1 = (a0 + 10) * B, len(F) - (a1 + 10) * B
        if i1 - i0 < 20 * B: continue
        mode = "both" if a0 >= 3 and a1 >= 3 else "start" if a0 >= 3 else "end" if a1 >= 3 else None
        if mode is None: continue
        z0 = F[:(a0 - 1) * B].mean(0) if a0 >= 3 else None
        z1 = F[len(F) - (a1 - 1) * B:].mean(0) if a1 >= 3 else None
        if mode == "both":
            t = (np.arange(i0, i1) - (a0 - 1) * B / 2) / (len(F) - (a1 - 1) * B / 2 - (a0 - 1) * B / 2)
            base = z0[None, :] + np.clip(t, 0, 1)[:, None] * (z1 - z0)[None, :]
        else:
            base = (z0 if mode == "start" else z1)[None, :]
        X = F[i0:i1] - base
        w = wear[wear.cut == k].iloc[0]
        rows.append(dict(c=c, cut=k, zero=mode, VB=[round(float(w[f"flute_{j}"]) / 1000, 5) for j in (1, 2, 3)], F=X.mean(0).round(3).tolist(), rms=X.std(0).round(3).tolist()))
    print(c, sum(1 for r in rows if r["c"] == c), "cuts", flush=True)
json.dump({"source": "PHM Society 2010 data challenge (milling), c1/c4/c6 raw force records, reduced by scripts/phm-means.py",
           "rpm": 10400, "feed": 1555, "ae": 0.125, "ap": 0.2, "D": 6, "flutes": 3, "units": {"VB": "mm", "F": "N"},
           "axes": "dynamometer x, y, z as recorded (force on the work)", "rows": rows}, open(out, "w"), separators=(",", ":"))
