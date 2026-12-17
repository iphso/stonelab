"""Extract AMJUEL H.4 double-polynomial fits <sigma v>(n_e, T) for the hydrogen-molecule reactions
from EIRENE's amjuel.tex (https://eirene.de/old_eirene/amjuel.tex, D. Reiter, FZ Juelich).

ln <sv>[cm^3/s] = sum_{i,j} a[i][j] (ln T[eV])^i (ln (n_e[cm^-3] / 1e8))^j,  a[T-index][E-index].
Usage: python3 -I amjuel_h4_extract.py <amjuel.tex> <out.json>
"""
import json, re, sys

WANT = ["2.2.5g", "2.2.9", "2.2.10", "2.2.11", "2.2.12", "2.2.14", "3.2.3r", "3.2.3d", "3.2.3i", "2.2.17r", "2.2.17d", "2.1.5"]
lines = open(sys.argv[1], encoding="latin-1").read().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("\\section{H.4"))
end = next(i for i, l in enumerate(lines) if l.startswith("\\section{H.5"))
out = {}
i = start
while i < end:
    m = re.match(r"^Reaction (\S+)\s+(.*)", lines[i])
    if m and m.group(1) in WANT and m.group(1) not in out:
        name, label = m.group(1), m.group(2).strip().rstrip("}")
        a = [[None] * 9 for _ in range(9)]
        cols = None
        j = i + 1
        while j < end and not lines[j].startswith("N2MAX"):
            e = re.match(r"^\s*E-Index:\s+(\d+)\s+(\d+)\s+(\d+)", lines[j])
            if e:
                cols = [int(x) for x in e.groups()]
            r = re.match(r"^\s+(\d)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", lines[j])
            if r and cols:
                ti = int(r.group(1))
                for c, v in zip(cols, r.groups()[1:]):
                    a[ti][c] = float(v.replace("D", "E"))
            j += 1
        if all(x is not None for row in a for x in row):
            out[name] = {"label": label, "coeffs_T_by_E": a, "line": i + 1}
        i = j
    i += 1
missing = [w for w in WANT if w not in out]
print("extracted", sorted(out), "missing", missing)
json.dump({"source": "AMJUEL (EIRENE), H.4 fits, amjuel.tex via eirene.de/old_eirene; ln<sv>[cm3/s] = sum a[i][j] lnT^i ln(ne_cm3/1e8)^j", "reactions": out}, open(sys.argv[2], "w"), indent=1)
