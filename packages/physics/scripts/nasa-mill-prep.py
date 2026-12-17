# Reduce the NASA Ames / UC Berkeley milling wear set (Agogino & Goebel, mill.mat, data.nasa.gov "Milling Wear")
# to one row per run: case, run, time (min), measured flank wear VB (mm, or null), depth of cut (mm), feed (mm/rev),
# material (1 cast iron, 2 steel J45), and the spindle motor DC current while cutting.
#   python3 nasa-mill-prep.py mill.mat out.json
# Current: 3rd percentile of the 36 s record is the idle level (the record starts before entry), 75th percentile the
# in-cut level; net = cut - idle, in volts of an uncalibrated current converter (ratios only). The channel clips at
# 9.995 V: runs whose 75th percentile exceeds 9.9 V are flagged sat (a lower bound). Records with non-finite or
# corrupt samples (case 2 run 1, case 12 run 1) are dropped from the current, kept for VB.
import sys, json, numpy as np, scipy.io as sio

m = sio.loadmat(sys.argv[1], squeeze_me=True, struct_as_record=False)["mill"]
rows = []
for r in m:
    dc = np.asarray(r.smcDC, float)
    ok = np.isfinite(dc) & (np.abs(dc) < 20)
    vb = float(r.VB) if np.size(r.VB) and np.isfinite(r.VB) else None
    row = dict(case=int(r.case), run=int(r.run), t=float(r.time), VB=vb, DOC=float(r.DOC), feed=float(r.feed), material=int(r.material), net=None, sat=False)
    if ok.all() and dc.size == 9000:
        idle, cut = np.percentile(dc, 3), np.percentile(dc, 75)
        if cut - idle > 0.3:
            row["net"] = round(float(cut - idle), 3); row["sat"] = bool(cut > 9.9)
    rows.append(row)
json.dump({"source": "NASA Ames milling data set (Agogino, Goebel 2007), mill.mat, reduced by scripts/nasa-mill-prep.py", "rpm": 826, "Vc": 200, "cutter": "70 mm face mill, 6 KC710 inserts", "runs": rows}, open(sys.argv[2], "w"), separators=(",", ":"))
print(len(rows), "runs")
