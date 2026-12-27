#!/usr/bin/env python3
"""OpenFOAM (v2412) reference for rung 21, the 90-degree square bend (NASA CR-3367), laminar Re 790:
the same domain and inflow as run_bend.ts on a body-fitted hex mesh (blockMesh, arc edges):
  - upstream duct x in [-Lup, 0], y in [ri, ro]; bend (centre at the origin) to y = 0; downstream duct
    y in [-Ld, 0], x in [ri, ro]; half span z in [0, D/2] with symmetryPlane at z = 0;
  - uniform inlet velocity V_b at x = -Lup, fixed p = 0 at y = -Ld, no-slip elsewhere;
  - simpleFoam (SIMPLEC), laminar, linearUpwind convection.
Velocities are probed (cellPoint interpolation) at the 400 measured points; post.py compares.

    python3 make_case.py <case dir> --h 1 --lup 400
    docker run --rm -u $(id -u):$(id -g) -v <case>:/case --entrypoint bash opencfd/openfoam-default:2412 \\
      -c "source /usr/lib/openfoam/openfoam2412/etc/bashrc && cd /case && blockMesh > log.blockMesh && \\
          decomposePar > log.decompose && mpirun -np 8 simpleFoam -parallel > log.simpleFoam && \\
          reconstructPar -latestTime > log.reconstruct"
    python3 post.py <case dir>
"""
import argparse, json, math, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--h", type=float, default=1.0, help="cell size in the cross-section and bend, mm")
ap.add_argument("--lup", type=float, default=400, help="upstream duct length, mm")
ap.add_argument("--ld", type=float, default=200, help="downstream duct length, mm")
ap.add_argument("--hup", type=float, default=2, help="streamwise cell size of the straight ducts, multiple of h")
ap.add_argument("--np", type=int, default=8)
ap.add_argument("--iters", type=int, default=6000)
ap.add_argument("--re", type=float, default=790, help="790 (laminar) or 40000 (kOmegaSST, wall functions)")
ap.add_argument("--int", type=float, default=0.03, help="inlet turbulence intensity (turbulent case)")
A = ap.parse_args()
C = A.case
for d in ("system", "constant", "0"):
    os.makedirs(f"{C}/{d}", exist_ok=True)
D, ri, ro, Hs = 40.0, 72.0, 112.0, 20.0
Re, rho, mu = A.re, 998.2, 1.002e-3
turb = Re > 2300
nu = mu / rho
Vb = Re * mu / (rho * D * 1e-3)
here = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(here, "..", "data", "turbulent_re40000.json" if turb else "laminar_re790_U.json")))
# Both files as [span, U] pairs per gap (the laminar file lists U on a common span set).
for st in data["stations"]:
    st["U"] = {g: (v if isinstance(v[0], list) else [[data["span"][q], e] for q, e in enumerate(v) if e is not None]) for g, v in st["U"].items()}

nG, nZ = round(D / A.h), round(Hs / A.h)
nUp, nDn = round(A.lup / (A.hup * A.h)), round(A.ld / (A.hup * A.h))
nB = round((math.pi / 2) * 0.5 * (ri + ro) / A.h)
sec = [((-A.lup, ri), (-A.lup, ro)), ((0, ri), (0, ro)), ((ri, 0), (ro, 0)), ((ri, -A.ld), (ro, -A.ld))]
verts = []
for s in range(4):
    for t in (0, Hs):
        for side in (0, 1):
            x, y = sec[s][side]
            verts.append(f"    ({x:g} {y:g} {t:g})")
P = lambda s, side, t: 4 * s + 2 * t + side


def hexb(s, n):
    v = [P(s, 0, 0), P(s + 1, 0, 0), P(s + 1, 1, 0), P(s, 1, 0), P(s, 0, 1), P(s + 1, 0, 1), P(s + 1, 1, 1), P(s, 1, 1)]
    return f"    hex ({' '.join(map(str, v))}) ({n} {nG} {nZ}) simpleGrading (1 1 1)"


c45 = math.cos(math.pi / 4)
edges = [f"    arc {P(1, side, t)} {P(2, side, t)} ({r * c45:.9g} {r * c45:.9g} {Hs if t else 0:g})" for side, r in ((0, ri), (1, ro)) for t in (0, 1)]


def face(s0, s1, side0, side1, t0, t1):
    return f"({P(s0, side0, t0)} {P(s1, side1, t1)})"


def quad(a, b, c, d):
    return f"            ({a} {b} {c} {d})"


walls = []
for s in range(3):
    walls += [quad(P(s, 0, 0), P(s, 0, 1), P(s + 1, 0, 1), P(s + 1, 0, 0)),  # inner
              quad(P(s, 1, 0), P(s + 1, 1, 0), P(s + 1, 1, 1), P(s, 1, 1)),  # outer
              quad(P(s, 0, 1), P(s, 1, 1), P(s + 1, 1, 1), P(s + 1, 0, 1))]  # z = D/2 side wall
sym = [quad(P(s, 0, 0), P(s + 1, 0, 0), P(s + 1, 1, 0), P(s, 1, 0)) for s in range(3)]
hdr = lambda cls, obj: f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"
open(f"{C}/system/blockMeshDict", "w").write(hdr("dictionary", "blockMeshDict") + f"""
scale 0.001;
vertices
(
{chr(10).join(verts)}
);
blocks
(
{hexb(0, nUp)}
{hexb(1, nB)}
{hexb(2, nDn)}
);
edges
(
{chr(10).join(edges)}
);
boundary
(
    inlet {{ type patch; faces ( {quad(P(0, 0, 0), P(0, 1, 0), P(0, 1, 1), P(0, 0, 1)).strip()} ); }}
    outlet {{ type patch; faces ( {quad(P(3, 0, 0), P(3, 0, 1), P(3, 1, 1), P(3, 1, 0)).strip()} ); }}
    sym {{ type symmetryPlane; faces (
{chr(10).join(sym)}
    ); }}
    walls {{ type wall; faces (
{chr(10).join(walls)}
    ); }}
);
""")

open(f"{C}/constant/transportProperties", "w").write(hdr("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu:.9g};\n")
mt = "simulationType RAS;\nRAS { model kOmegaSST; turbulence on; printCoeffs on; }\n" if turb else "simulationType laminar;\n"
open(f"{C}/constant/momentumTransport", "w").write(hdr("dictionary", "momentumTransport") + mt)
open(f"{C}/constant/turbulenceProperties", "w").write(hdr("dictionary", "turbulenceProperties") + mt)
if turb:
    # Inlet turbulence as run_bend.ts: k = 1.5 (I V_b)^2, omega = sqrt(k) / (Cmu^0.25 l), l = 0.1 D.
    kIn = 1.5 * (A.int * Vb) ** 2
    wIn = math.sqrt(kIn) / (0.09 ** 0.25 * 0.1 * D * 1e-3)
    for name, cls, dim, val, wall in (("k", "volScalarField", "[0 2 -2 0 0 0 0]", kIn, "kqRWallFunction; value uniform %g" % kIn),
                                      ("omega", "volScalarField", "[0 0 -1 0 0 0 0]", wIn, "omegaWallFunction; value uniform %g" % wIn),
                                      ("nut", "volScalarField", "[0 2 -1 0 0 0 0]", 0, "nutkWallFunction; value uniform 0")):
        inl = "calculated; value uniform 0" if name == "nut" else f"fixedValue; value uniform {val:.9g}"
        out = "calculated; value uniform 0" if name == "nut" else f"inletOutlet; inletValue uniform {val:.9g}; value uniform {val:.9g}"
        open(f"{C}/0/{name}", "w").write(hdr(cls, name) + f"""dimensions {dim};
internalField uniform {val:.9g};
boundaryField
{{{{
    inlet {{{{ type {inl}; }}}}
    outlet {{{{ type {out}; }}}}
    walls {{{{ type {wall}; }}}}
    sym {{{{ type symmetryPlane; }}}}
}}}}
""".replace("{{", "{").replace("}}", "}"))
open(f"{C}/0/U", "w").write(hdr("volVectorField", "U") + f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
    inlet {{ type fixedValue; value uniform ({Vb:.9g} 0 0); }}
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

# Probe points (m): the measured stations, as run_bend.ts maps them.
pts = []
for st in data["stations"]:
    for g in st["U"]:
        for s, _ in st["U"][g]:
            gg, z = float(g), s * Hs
            if st["kind"] == "up":
                x, y = st["x"] * D, ro - gg * D
            elif st["kind"] == "down":
                x, y = ro - gg * D, -st["x"] * D
            else:
                phi, r = math.radians(90 - st["x"]), ro - gg * D
                x, y = r * math.cos(phi), r * math.sin(phi)
            pts.append(f"            ({x * 1e-3:.9g} {y * 1e-3:.9g} {z * 1e-3:.9g})")
# Wall-pressure taps (Table III): gap 0 / span 0 on the outer wall in the symmetry plane, the rest on the
# side wall; probed 0.25 mm inside the fluid.
taps = []
for w in data.get("wallPressure", []):
    for gg, s, _ in w["Cp"]:
        phi = math.radians(90 - w["theta"])
        r = ro - max(gg * D, 0.25)
        z = min(s * Hs, Hs - 0.25)
        taps.append(f"            ({r * math.cos(phi) * 1e-3:.9g} {r * math.sin(phi) * 1e-3:.9g} {z * 1e-3:.9g})")
pprobe = f"""    probesP {{ type probes; libs (sampling); fields (p); interpolationScheme cell; writeControl writeTime; probeLocations (
{chr(10).join(taps)}
        ); }}""" if taps else ""
# Section-mean pressure at x_H = -0.5 and +2.5 (for the loss coefficient).
open(f"{C}/system/controlDict", "w").write(hdr("dictionary", "controlDict") + f"""application simpleFoam;
startFrom latestTime; startTime 0; stopAt endTime; endTime {A.iters}; deltaT 1;
writeControl timeStep; writeInterval {A.iters}; purgeWrite 1; writeFormat ascii; writePrecision 10;
runTimeModifiable false;
functions
{{
    probesU
    {{
        type probes; libs (sampling); fields (U); interpolationScheme cellPoint;
        writeControl writeTime;
        probeLocations
        (
{chr(10).join(pts)}
        );
    }}
{pprobe}
    pUp {{ type surfaceFieldValue; libs (fieldFunctionObjects); writeControl writeTime; log false; writeFields false;
        regionType sampledSurface; name pUp; operation areaAverage; fields (p);
        sampledSurfaceDict {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point ({-0.5 * D * 1e-3} 0 0); normal (1 0 0); }} interpolate false; }} }}
    pDn {{ type surfaceFieldValue; libs (fieldFunctionObjects); writeControl writeTime; log false; writeFields false;
        regionType sampledSurface; name pDn; operation areaAverage; fields (p);
        sampledSurfaceDict {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point (0 {-2.5 * D * 1e-3} 0); normal (0 1 0); }} interpolate false; }} }}
}}
""")
open(f"{C}/system/fvSchemes", "w").write(hdr("dictionary", "fvSchemes") + """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear; div((nu*dev2(T(grad(U))))) Gauss linear; div(phi,k) bounded Gauss linearUpwind grad(k); div(phi,omega) bounded Gauss linearUpwind grad(omega); }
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
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; residualControl { p 1e-7; U 1e-8; } }
relaxationFactors { equations { U 0.9; k 0.7; omega 0.7; } fields { p 1; } }
""")
open(f"{C}/system/decomposeParDict", "w").write(hdr("dictionary", "decomposeParDict") + f"numberOfSubdomains {A.np};\nmethod scotch;\n")
json.dump({"re": Re, "h": A.h, "lup": A.lup, "ld": A.ld, "Vb": Vb, "rho": rho, "cells": nG * nZ * (nUp + nB + nDn), "D": D}, open(f"{C}/case.json", "w"))
print(f"{C}: {nG} x {nZ} cross-section, {nUp} + {nB} + {nDn} streamwise = {nG * nZ * (nUp + nB + nDn)} cells, Vb {Vb:.5g} m/s")
