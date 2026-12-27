#!/usr/bin/env python3
"""OpenFOAM (v2412) reference for rung 22, the 180-degree square U-bend (ERCOFTAC case 006), on the
same domain and inflow as run_ubend.ts, with a body-fitted hex mesh (blockMesh, arc edges):
  - inlet duct x in [-L, 0], y in [ri, ro]; bend (centre at the origin) through x > 0 in two 90-degree
    blocks; outlet duct x in [0, -L], y in [-ro, -ri]; half span z in [0, D/2], symmetryPlane at z = 0;
  - inlet: the measured developed profile (data/inlet-data.dat, scaled to W_B, timeVaryingMappedFixedValue)
    or uniform W_B (--inlet uniform); k and omega uniform from the same intensity and length 0.07 D as
    run_ubend.ts; fixed p = 0 at the outlet; walls nutkWallFunction;
  - simpleFoam (SIMPLEC), kOmegaSST, linearUpwind.
Probes: U (cellPoint) at the 280 measured points, p on 20 x 10 points across each duct 1 D from the bend.

    python3 make_case.py <case dir> --n 20
    docker run --rm -u $(id -u):$(id -g) -v <case>:/case --entrypoint bash opencfd/openfoam-default:2412 \\
      -c "source /usr/lib/openfoam/openfoam2412/etc/bashrc && cd /case && blockMesh > log.blockMesh && \\
          decomposePar > log.decompose && mpirun -np 8 simpleFoam -parallel > log.simpleFoam && \\
          reconstructPar -latestTime > log.reconstruct"
    python3 post.py <case dir>
"""
import argparse, glob, json, math, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--n", type=int, default=20, help="cells across D")
ap.add_argument("--l", type=float, default=None, help="duct lengths, in D (3 with the data inlet, 30 uniform)")
ap.add_argument("--hup", type=float, default=2, help="streamwise cell size of the straight ducts, multiple of h")
ap.add_argument("--inlet", default="data", choices=["data", "uniform", "lam"])
ap.add_argument("--re", type=float, default=56690.0)
ap.add_argument("--laminar", action="store_true")
ap.add_argument("--np", type=int, default=8)
ap.add_argument("--iters", type=int, default=6000)
A = ap.parse_args()
C = A.case
for d in ("system", "constant", "0"):
    os.makedirs(f"{C}/{d}", exist_ok=True)
D = 88.9
ri, ro, Hs = 2.857 * D, 3.857 * D, D / 2
Wb, Re, rho = 11.0, A.re, 1.2
nu = Wb * D * 1e-3 / Re
L = (A.l if A.l is not None else (3 if A.inlet == "data" else 30)) * D
h = D / A.n
here = os.path.dirname(os.path.abspath(__file__))
dd = os.path.join(here, "..", "data")


def rows(path):
    return [list(map(float, l.split())) for l in open(path) if l.strip() and (l.strip()[0].isdigit() or l.strip()[0] in "-.")]


# Inlet profile, as run_ubend.ts: bilinear on the (x half-span from the wall, y across) table, mean by
# 60 x 60 midpoint quadrature over the half section, scaled to W_B; intensity from the mean k.
inl = rows(os.path.join(dd, "inlet-data.dat"))
ixs, iys = sorted({r[0] for r in inl}), sorted({r[1] for r in inl})
W = {(r[0], r[1]): r[4] for r in inl}
K = {(r[0], r[1]): r[5] for r in inl}


def bil(tab, xm, ym):
    def f(c, v):
        i = 0
        while i < len(c) - 2 and c[i + 1] < v:
            i += 1
        return i, max(0.0, min(1.0, (v - c[i]) / (c[i + 1] - c[i])))
    i, a = f(ixs, xm)
    j, b = f(iys, ym)
    g = lambda p, q: tab[(ixs[p], iys[q])]
    return (1 - a) * (1 - b) * g(i, j) + a * (1 - b) * g(i + 1, j) + (1 - a) * b * g(i, j + 1) + a * b * g(i + 1, j + 1)


NQ = 60
wMean = sum(bil(W, (p + 0.5) / NQ * Hs * 1e-3, (q + 0.5) / NQ * D * 1e-3) for p in range(NQ) for q in range(NQ)) / NQ ** 2
kMean = sum(bil(K, (p + 0.5) / NQ * Hs * 1e-3, (q + 0.5) / NQ * D * 1e-3) for p in range(NQ) for q in range(NQ)) / NQ ** 2
I = math.sqrt(2 / 3 * kMean) / wMean if A.inlet == "data" else 0.03

nG, nZ = A.n, A.n // 2
nUp = round(L / (A.hup * h))
nB = round((math.pi / 2) * 0.5 * (ri + ro) / h)
# Sections: inlet plane, bend start (phi 90), phi 0, bend end (phi -90), outlet plane.
sec = [((-L, ri), (-L, ro)), ((0, ri), (0, ro)), ((ri, 0), (ro, 0)), ((0, -ri), (0, -ro)), ((-L, -ri), (-L, -ro))]
P = lambda s, side, t: 4 * s + 2 * t + side
verts = []
for s in range(5):
    for t in (0, Hs):
        for side in (0, 1):
            x, y = sec[s][side]
            verts.append(f"    ({x:.9g} {y:.9g} {t:g})")


def hexb(s, n):
    v = [P(s, 0, 0), P(s + 1, 0, 0), P(s + 1, 1, 0), P(s, 1, 0), P(s, 0, 1), P(s + 1, 0, 1), P(s + 1, 1, 1), P(s, 1, 1)]
    return f"    hex ({' '.join(map(str, v))}) ({n} {nG} {nZ}) simpleGrading (1 1 1)"


c45 = math.cos(math.pi / 4)
edges = []
for s, sgn in ((1, 1), (2, -1)):
    for side, r in ((0, ri), (1, ro)):
        for t in (0, 1):
            edges.append(f"    arc {P(s, side, t)} {P(s + 1, side, t)} ({r * c45:.9g} {sgn * r * c45:.9g} {Hs if t else 0:g})")
quad = lambda a, b, c, d: f"            ({a} {b} {c} {d})"
walls, sym = [], []
for s in range(4):
    walls += [quad(P(s, 0, 0), P(s, 0, 1), P(s + 1, 0, 1), P(s + 1, 0, 0)), quad(P(s, 1, 0), P(s + 1, 1, 0), P(s + 1, 1, 1), P(s, 1, 1)),
              quad(P(s, 0, 1), P(s, 1, 1), P(s + 1, 1, 1), P(s + 1, 0, 1))]
    sym.append(quad(P(s, 0, 0), P(s + 1, 0, 0), P(s + 1, 1, 0), P(s, 1, 0)))
hdr = lambda cls, obj: f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"
nl = "\n"
open(f"{C}/system/blockMeshDict", "w").write(hdr("dictionary", "blockMeshDict") + f"""
scale 0.001;
vertices
(
{nl.join(verts)}
);
blocks
(
{hexb(0, nUp)}
{hexb(1, nB)}
{hexb(2, nB)}
{hexb(3, nUp)}
);
edges
(
{nl.join(edges)}
);
boundary
(
    inlet {{ type patch; faces ( {quad(P(0, 0, 0), P(0, 1, 0), P(0, 1, 1), P(0, 0, 1)).strip()} ); }}
    outlet {{ type patch; faces ( {quad(P(4, 0, 0), P(4, 0, 1), P(4, 1, 1), P(4, 1, 0)).strip()} ); }}
    sym {{ type symmetryPlane; faces (
{nl.join(sym)}
    ); }}
    walls {{ type wall; faces (
{nl.join(walls)}
    ); }}
);
""")
mt = "simulationType laminar;\n" if A.laminar else "simulationType RAS;\nRAS { model kOmegaSST; turbulence on; printCoeffs on; }\n"
open(f"{C}/constant/transportProperties", "w").write(hdr("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu:.9g};\n")
open(f"{C}/constant/momentumTransport", "w").write(hdr("dictionary", "momentumTransport") + mt)
open(f"{C}/constant/turbulenceProperties", "w").write(hdr("dictionary", "turbulenceProperties") + mt)
kIn = 1.5 * (I * Wb) ** 2
wIn = math.sqrt(kIn) / (0.09 ** 0.25 * 0.07 * D * 1e-3)
for name, cls, dim, val, wall in (("k", "volScalarField", "[0 2 -2 0 0 0 0]", kIn, f"kqRWallFunction; value uniform {kIn:g}"),
                                  ("omega", "volScalarField", "[0 0 -1 0 0 0 0]", wIn, f"omegaWallFunction; value uniform {wIn:g}"),
                                  ("nut", "volScalarField", "[0 2 -1 0 0 0 0]", 0, "nutkWallFunction; value uniform 0")):
    inl_ = "calculated; value uniform 0" if name == "nut" else f"fixedValue; value uniform {val:.9g}"
    out = "calculated; value uniform 0" if name == "nut" else f"inletOutlet; inletValue uniform {val:.9g}; value uniform {val:.9g}"
    open(f"{C}/0/{name}", "w").write(hdr(cls, name) + f"dimensions {dim};\ninternalField uniform {val:.9g};\nboundaryField\n{{\n"
                                     f"    inlet {{ type {inl_}; }}\n    outlet {{ type {out}; }}\n    walls {{ type {wall}; }}\n    sym {{ type symmetryPlane; }}\n}}\n")
if A.inlet == "data":
    # Mapped inlet: points on x = -L, y = ri + y_data, z = Hs - x_data (x_data from the side wall).
    bd = f"{C}/constant/boundaryData/inlet"
    os.makedirs(f"{bd}/0", exist_ok=True)
    pts = [(-L * 1e-3, ri * 1e-3 + y, Hs * 1e-3 - x) for x in ixs for y in iys]
    vals = [(Wb * W[(x, y)] / wMean, 0.0, 0.0) for x in ixs for y in iys]
    open(f"{bd}/points", "w").write(hdr("vectorField", "points") + f"{len(pts)}\n(\n" + nl.join(f"({a:.9g} {b:.9g} {c:.9g})" for a, b, c in pts) + "\n)\n")
    open(f"{bd}/0/U", "w").write(hdr("vectorField", "U") + f"{len(vals)}\n(\n" + nl.join(f"({a:.9g} {b:g} {c:g})" for a, b, c in vals) + "\n)\n")
    inU = "timeVaryingMappedFixedValue; offset (0 0 0); setAverage off; mapMethod planarInterpolation"
elif A.inlet == "lam":
    # Fully developed laminar square-duct profile (series solution), mean W_B, as run_ubend.ts INLET=lam.
    def lam(Y, Z):
        return sum((-1) ** ((n - 1) // 2) / n ** 3 * (1 - math.cosh(n * math.pi * Z) / math.cosh(n * math.pi / 2)) * math.cos(n * math.pi * Y) for n in range(1, 60, 2))
    NQ = 80
    m = sum(lam(-0.5 + (p + 0.5) / NQ, -0.5 + (q + 0.5) / NQ) for p in range(NQ) for q in range(NQ)) / NQ ** 2
    bd = f"{C}/constant/boundaryData/inlet"
    os.makedirs(f"{bd}/0", exist_ok=True)
    NY, NZ = 61, 31
    pts = [(-L * 1e-3, (ri + a / (NY - 1) * D) * 1e-3, b / (NZ - 1) * Hs * 1e-3) for a in range(NY) for b in range(NZ)]
    vals = [(Wb * lam(a / (NY - 1) - 0.5, b / (NZ - 1) * 0.5) / m, 0.0, 0.0) for a in range(NY) for b in range(NZ)]
    open(f"{bd}/points", "w").write(hdr("vectorField", "points") + f"{len(pts)}\n(\n" + nl.join(f"({a:.9g} {b:.9g} {c:.9g})" for a, b, c in pts) + "\n)\n")
    open(f"{bd}/0/U", "w").write(hdr("vectorField", "U") + f"{len(vals)}\n(\n" + nl.join(f"({a:.9g} {b:g} {c:g})" for a, b, c in vals) + "\n)\n")
    inU = "timeVaryingMappedFixedValue; offset (0 0 0); setAverage off; mapMethod planarInterpolation"
else:
    inU = f"fixedValue; value uniform ({Wb:.9g} 0 0)"
open(f"{C}/0/U", "w").write(hdr("volVectorField", "U") + f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
    inlet {{ type {inU}; }}
    outlet {{ type zeroGradient; }}
    walls {{ type noSlip; }}
    sym {{ type symmetryPlane; }}
}}
""")
open(f"{C}/0/p", "w").write(hdr("volScalarField", "p") + """dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls { type zeroGradient; }
    sym { type symmetryPlane; }
}
""")

# Probe points (m), as run_ubend.ts maps them: Psi -> polar 90 - Psi, r = ri + y/D D, z = Hs - x/D D.
probe = []
for psi in (0, 45, 90, 135, 180):
    for r in rows(os.path.join(dd, f"sqd-vel-{psi:03d}.dat")):
        phi, rr, z = math.radians(90 - psi), ri + r[1] * D, Hs - r[0] * D
        probe.append(f"            ({rr * math.cos(phi) * 1e-3:.9g} {rr * math.sin(phi) * 1e-3:.9g} {z * 1e-3:.9g})")
ptaps = []
for sgn in (1, -1):  # inlet duct (y > 0) then outlet duct, 1 D from the bend
    for a in range(20):
        for b in range(10):
            y = sgn * (ri + (a + 0.5) / 20 * D)
            ptaps.append(f"            ({-D * 1e-3:.9g} {y * 1e-3:.9g} {(b + 0.5) / 10 * Hs * 1e-3:.9g})")
open(f"{C}/system/controlDict", "w").write(hdr("dictionary", "controlDict") + f"""application simpleFoam;
startFrom latestTime; startTime 0; stopAt endTime; endTime {A.iters}; deltaT 1;
writeControl timeStep; writeInterval {A.iters}; purgeWrite 1; writeFormat ascii; writePrecision 10;
runTimeModifiable false;
functions
{{
    probesU {{ type probes; libs (sampling); fields (U); interpolationScheme cellPoint; writeControl writeTime; probeLocations (
{nl.join(probe)}
        ); }}
    probesP {{ type probes; libs (sampling); fields (p); interpolationScheme cellPoint; writeControl writeTime; probeLocations (
{nl.join(ptaps)}
        ); }}
}}
""")
open(f"{C}/system/fvSchemes", "w").write(hdr("dictionary", "fvSchemes") + """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear; div(phi,k) bounded Gauss linearUpwind grad(k); div(phi,omega) bounded Gauss linearUpwind grad(omega); }
wallDist { method meshWave; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
open(f"{C}/system/fvSolution", "w").write(hdr("dictionary", "fvSolution") + """solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; residualControl { p 1e-6; U 1e-7; k 1e-7; omega 1e-7; } }
relaxationFactors { equations { U 0.9; k 0.7; omega 0.7; } fields { p 1; } }
""")
open(f"{C}/system/decomposeParDict", "w").write(hdr("dictionary", "decomposeParDict") + f"numberOfSubdomains {A.np};\nmethod scotch;\n")
cells = nG * nZ * (2 * nUp + 2 * nB)
json.dump({"n": A.n, "inlet": A.inlet, "re": A.re, "laminar": A.laminar, "L": L, "Wb": Wb, "D": D, "cells": cells, "intensity": I}, open(f"{C}/case.json", "w"))
print(f"{C}: {nG} x {nZ} cross-section, {nUp} + 2 x {nB} + {nUp} streamwise = {cells} cells, intensity {I:.4f}, nu {nu:.4g}")
