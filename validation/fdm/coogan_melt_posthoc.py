"""POST HOC (2026-12-03): does Coogan & Kazmer's HIPS data allow the deposit to be colder than the melt at high flow?
Usage: python3 -I coogan_melt_posthoc.py data.xlsx [perimeter_mm] [h_W_m2K]

Runs coogan_healing.py unchanged (same calibration on conditions 1 and 12, same held-out score) with the landing
temperature replaced by a PLA hot-end model of the drop below the melt reading at the road's flow
(packages/physics/src/manufacturing/fdm/melt.ts; Q = stadium(w, h) x v). Coogan's in-line melt reading itself does
not fall with flow (within 3 K of set at 1000-4000 mm/min), so it reads the wall, not the mean leaving the nozzle.
The conditions that discriminate are the fast ones at 225-250 C (6, 9), which healed fully as measured. Models are
for PLA hot ends, not Coogan's (unknown) one: this asks whether drops of that size are compatible with the data.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coogan_healing as ch

def fraction(Q, f, Tin=25.0):
    def m(T, q):
        if q <= 0: g = 0.0
        elif q < Q[0]: g = f[0] * q / Q[0]
        else:
            g = f[-1]
            for i in range(1, len(Q)):
                if q <= Q[i]: s = (q - Q[i-1]) / (Q[i] - Q[i-1]); g = f[i-1] + s * (f[i] - f[i-1]); break
        return T - g * (T - Tin)
    return m
def badarinath(T, q):
    t, Q = min(235, max(185, T)), min(13, max(3, q))
    return T - t + (-5.98 + 0.9187 * t + 2.361 * Q - 0.06197 * Q * Q - 0.01159 * t * Q)
MODELS = {'measured melt (as frozen)': None,
          'zhang21': fraction([3.94, 5.94, 7.86, 10.64], [1/175, 5/175, 8/175, 11/175]),
          'badarinath22': badarinath,
          'hutchinson24': fraction([2.0, 4.0, 6.0, 8.0], [6/190, 20/190, 36/190, 51/190])}

P = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
orig = ch.history
for name, model in MODELS.items():
    def patched(w, h, b, Tm, Tbed, Tinf, tl, hconv, model=model):
        if model is not None:
            area = (w - h) * h + math.pi * h * h / 4  # mm^2
            Tm = model(Tm, area * P / tl)             # mm^3/s: P / tl is the nozzle speed
        out = orig(w, h, b, Tm, Tbed, Tinf, tl, hconv); return out  # orig sets tsub on the global `history`, i.e. on this wrapper
    ch.history = patched
    print(f'===== {name}', flush=True)
    ch.main()
