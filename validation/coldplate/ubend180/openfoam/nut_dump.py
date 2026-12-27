#!/usr/bin/env python3
# Rung 22 diagnostic (run_ubend.ts FROZEN=): OpenFOAM cell centres (m), nut, omega, k of the latest time
# as float64 rows. Needs C (writeCellCentres).   python3 nut_dump.py <case dir> <out.bin>
import re, struct, sys
case, out = sys.argv[1], sys.argv[2]
import os
T = sorted((d for d in os.listdir(case) if re.fullmatch(r"[\d.]+", d) and d != "0"), key=float)[-1]
def field(name, vec=False):
    t = open(f"{case}/{T}/{name}").read()
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*\n?(\d+)\s*\n?\(", t)
    n = int(m.group(1)); body = t[m.end(): t.index("\n)", m.end())]
    if vec: return [tuple(map(float, s.split())) for s in re.findall(r"\(([^()]*)\)", body)][:n]
    return list(map(float, body.split()[:n]))
C = field("C", True); nut = field("nut"); om = field("omega"); k = field("k")
with open(out, "wb") as f:
    for (x, y, z), a, b, c in zip(C, nut, om, k): f.write(struct.pack("<6d", x, y, z, a, b, c))
print(len(C))
