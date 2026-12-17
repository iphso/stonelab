# Reduce the PHM 2010 milling set (6 mm 3-flute carbide ball end mill, stainless HRC52, 10400 rpm, 1555 mm/min,
# radial 0.125 mm, axial 0.2 mm; Kistler dynamometer, 50 kHz; per-flute flank wear after each cut) to one row per
# cut: wear, and the force over one tooth period.
#   python3 phm-prep.py <root containing c1/c1/c_1_001.csv ...> out.json [cutters, default 1,4,6]
# The charge amplifiers drift between and within cuts, so absolute means are not used. Each 0.1 s window gets its
# own spindle frequency (from the tooth line, 3 f0), and its tooth harmonics k = 1..K (frequency 3 k f0) of Fx,
# Fy, Fz; the window's phase reference is Fz's tooth fundamental (the strongest line, and it grows steadily with
# wear; Fx's fundamental passes through zero early in life). Rotating harmonic k by -k * that phase removes the
# window's time origin, so the windows average to a tooth-period wave (teeth averaged, offset removed) with Fz's
# fundamental at phase 0. coh: |mean| / mean |.| over windows per harmonic (1 = same phase in every window).
# Middle 80 % of each record only.
import sys, json, numpy as np, pandas as pd

FS, W, K, REF = 50000, 5000, 8, 2
root, out = sys.argv[1], sys.argv[2]
cutters = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else "1,4,6").split(",")]
t = np.arange(W) / FS; win = np.hanning(W); f0s = np.arange(172.8, 174.6, 0.005)
E3 = np.exp(-2j * np.pi * 3 * np.outer(f0s, t)) * win  # tooth-line search basis

def cut_row(F):
    n = len(F); F = F[n // 10: 9 * n // 10]
    acc = np.zeros((3, K), complex); mag = np.zeros((3, K)); nw = 0; f0l = []
    for i in range(0, len(F) - W + 1, W):
        b = F[i:i + W] - F[i:i + W].mean(0)
        p = np.abs(E3 @ b[:, 0]) + np.abs(E3 @ b[:, 1]) + np.abs(E3 @ b[:, 2])
        f0 = f0s[int(np.argmax(p))]; f0l.append(f0)
        H = np.array([[(b[:, j] * win) @ np.exp(-2j * np.pi * 3 * k * f0 * t) * 2 / win.sum() for k in range(1, K + 1)] for j in range(3)])
        th = np.angle(H[REF, 0])
        acc += H * np.exp(-1j * th * np.arange(1, K + 1)); mag += np.abs(H); nw += 1
    H = acc / nw
    return dict(f0=float(np.mean(f0l)), re=H.real.round(4).tolist(), im=H.imag.round(4).tolist(), coh=(np.abs(acc) / np.maximum(mag, 1e-12)).round(3).tolist())

rows = []
for c in cutters:
    wear = pd.read_csv(f"{root}/c{c}/c{c}_wear.csv")
    for _, w in wear.iterrows():
        k = int(w["cut"])
        F = pd.read_csv(f"{root}/c{c}/c{c}/c_{c}_{k:03d}.csv", header=None, usecols=[0, 1, 2]).to_numpy(float)
        r = cut_row(F); r.update(cutter=c, cut=k, VB=[round(float(w[f"flute_{i}"]) / 1000, 5) for i in (1, 2, 3)], seconds=round(len(F) / FS, 3))
        rows.append(r)
        if k % 50 == 0: print(c, k, flush=True)
json.dump({"source": "PHM Society 2010 data challenge (milling), c1 c4 c6; reduced by scripts/phm-prep.py", "rpm": 10400, "feed": 1555, "ae": 0.125, "ap": 0.2, "D": 6, "flutes": 3, "harmonics": K, "phaseRef": "Fz tooth fundamental", "rows": rows}, open(out, "w"), separators=(",", ":"))
print(len(rows), "cuts")
