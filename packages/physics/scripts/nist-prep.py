# Reduce NIST mds2-3121 dynamometer passes to mean forces and tooth-period-averaged waveforms.
import sys, glob, json, os, re
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
root = sys.argv[1]
params = {}  # pass -> rpm, ap_in, ae_in, fz_in
P = [(1,2500,.125,.001),(2,2500,.125,.002),(3,2500,.125,.003),(4,2500,.125,.004),(5,2500,.125,.005),(6,2500,.125,.006),
     (7,5000,.125,.001),(8,5000,.125,.002),(9,5000,.125,.003),(10,5000,.125,.004),(11,5000,.125,.005),(12,5000,.125,.006),
     (13,2500,.25,.001),(14,2500,.25,.002),(15,2500,.25,.003),(16,2500,.25,.004),(17,2500,.25,.005),(18,2500,.25,.006)]
for p,r,ae,fz in P: params[p] = dict(rpm=r, ap=0.25*25.4, ae=ae*25.4, fz=fz*25.4)
fs = 50000.0

def one(path):
    p = int(re.search(r"Pass (\d+)\.txt", path).group(1))
    d = pd.read_csv(path, skiprows=18, header=None, skipinitialspace=True, dtype=float).to_numpy()
    F = np.stack([-d[:,2], d[:,3], -d[:,4]], 1)  # force on tool, machine frame
    F -= np.median(F[: int(0.5*fs)], 0)
    w = int(0.05*fs)
    mag = np.convolve(np.linalg.norm(F[:, :2], axis=1), np.ones(w)/w, "same")
    on = mag > 0.3*np.percentile(mag, 99)
    # longest contiguous run
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    runs = edges.reshape(-1, 2); k = np.argmax(runs[:,1]-runs[:,0]); a, b = runs[k]
    L = b - a; a, b = a + int(0.2*L), b - int(0.2*L)
    seg = F[a:b]
    pr = params[p]; ft = pr["rpm"]/60*3
    # refine tooth frequency from the spectrum of Fx
    n = len(seg); spec = np.abs(np.fft.rfft(seg[:,0]-seg[:,0].mean(), n*4)); fr = np.fft.rfftfreq(n*4, 1/fs)
    m = (fr > ft*0.95) & (fr < ft*1.05); ft = fr[m][np.argmax(spec[m])]
    nb = 120
    ph = ((np.arange(n)/fs)*ft) % 1.0; idx = (ph*nb).astype(int)
    wave = np.stack([np.bincount(idx, seg[:,j], nb)/np.bincount(idx, None, nb) for j in range(3)], 1)
    # revolution fold for runout: peak of |Fxy| per tooth within a revolution
    phr = ((np.arange(n)/fs)*ft/3) % 1.0; ir = (phr*3*nb).astype(int)
    rev = np.stack([np.bincount(ir, seg[:,j], 3*nb)/np.maximum(1,np.bincount(ir, None, 3*nb)) for j in range(2)], 1)
    pk = [float(np.max(np.hypot(rev[t*nb:(t+1)*nb,0], rev[t*nb:(t+1)*nb,1]))) for t in range(3)]
    return dict(pass_=p, **pr, t0=a/fs, t1=b/fs, toothHz=float(ft), mean=seg.mean(0).tolist(), std=seg.std(0).tolist(),
                wave=wave.round(2).tolist(), toothPeaks=pk)

files = sorted(glob.glob(os.path.join(root, "**", "Pass *.txt"), recursive=True))
with ProcessPoolExecutor(9) as ex: out = list(ex.map(one, files))
out.sort(key=lambda o: o["pass_"])
for o in out:
    print(o["pass_"], o["rpm"], round(o["ae"],2), round(o["fz"],4), "t", round(o["t0"],1), round(o["t1"],1), "Hz", round(o["toothHz"],2),
          "mean", [round(v,1) for v in o["mean"]], "peaks", [round(v) for v in o["toothPeaks"]])
json.dump(out, open(sys.argv[2], "w"))
