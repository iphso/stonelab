#!/usr/bin/env python3
"""OpenFOAM (v2412) reference for rung 20, the round impinging jet: axisymmetric wedge (5 degrees about
the jet axis y), kOmegaSST, simpleFoam, with the same inflow and openings as run_jet.ts:
  - jet exit r < D/2 at y = H: 1/7-power pipe profile (nonuniform face values), k and omega from 4% / 0.07 D;
  - the rest of y = H and the far side r = 6D: totalPressure p0 = 0 openings
    (pressureInletOutletVelocity, inletOutlet k / omega / T);
  - plate y = 0: no-slip, wall-resolved (nutLowReWallFunction, nut = 0 on the wall), uniform heat flux
    q through the temperature's fixedGradient q / k.
Temperature is a passive scalar (scalarTransport function object, D = nu / Pr + nut / Pr_t), so Nu(r)
= q D / (k (T_w - T_jet)) with T_w the plate patch value.

    python3 make_case.py <case dir> --hd 2 --re 23000 --nr 160 --ny 120
    docker run --rm -u $(id -u):$(id -g) -v <case>:/case --entrypoint bash opencfd/openfoam-default:2412 \\
      -c "source /usr/lib/openfoam/openfoam2412/etc/bashrc && cd /case && blockMesh > log.blockMesh && simpleFoam > log.simpleFoam"
    python3 post.py <case dir> $STONELAB_DATA/ercoftac/case025/ij2lr-nuss.dat
"""
import argparse, math, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--hd", type=float, default=2)
ap.add_argument("--re", type=float, default=23000)
ap.add_argument("--nj", type=int, default=40, help="radial cells across the jet (uniform)")
ap.add_argument("--nr", type=int, default=120, help="radial cells from D/2 to 6D")
ap.add_argument("--ny", type=int, default=120)
ap.add_argument("--gy", type=float, default=400, help="cell size ratio, mid-gap to plate")
ap.add_argument("--iters", type=int, default=8000)
A = ap.parse_args()
C = A.case
for d in ("system", "constant", "0"):
    os.makedirs(f"{C}/{d}", exist_ok=True)
D = 0.02
R, H, Lr = D / 2, A.hd * D, 6 * D
rho, mu, cp, Pr, Prt = 1.2, 1.8e-5, 1005, 0.71, 0.85
nu = mu / rho
k = mu * cp / Pr
q = 1000.0
Ub = A.re * nu / D
Umax = Ub / (2 * 49 / (8 * 15))
th = math.radians(2.5)
c, s = math.cos(th), math.sin(th)


def hdr(cls, obj):
    return "FoamFile { version 2.0; format ascii; class %s; object %s; }\n" % (cls, obj)


def w(path, txt):
    with open(f"{C}/{path}", "w") as f:
        f.write(txt)


# Vertices: radius r_i at heights 0 and H, front (-z) and back (+z) wedge sides.
rs = [0.0, R, Lr]
V = []
for y in (0.0, H):
    for r in rs:
        V.append((r * c, y, -r * s))
        V.append((r * c, y, r * s))
idx = lambda yi, ri, side: 2 * (3 * yi + ri) + (side if ri > 0 else 0)  # noqa: E731  (axis vertices collapsed)
vtx = "\n".join(f"  ({x:.10g} {y:.10g} {z:.10g})" for x, y, z in V)


def hexb(ri):
    # x (radial), y (axial), z (wedge): front side z- (side 0), back z+ (side 1)
    v = [idx(0, ri, 0), idx(0, ri + 1, 0), idx(1, ri + 1, 0), idx(1, ri, 0), idx(0, ri, 1), idx(0, ri + 1, 1), idx(1, ri + 1, 1), idx(1, ri, 1)]
    return " ".join(map(str, v))


gy = A.gy
ygrad = f"((0.5 0.5 {gy}) (0.5 0.5 {1 / 4}))"  # fine at the plate (y = 0), moderately fine at the exit
w("system/blockMeshDict", hdr("dictionary", "blockMeshDict") + f"""
convertToMeters 1;
vertices (
{vtx}
);
blocks (
  hex ({hexb(0)}) ({A.nj} {A.ny} 1) simpleGrading (1 {ygrad} 1)
  hex ({hexb(1)}) ({A.nr} {A.ny} 1) simpleGrading (12 {ygrad} 1)
);
edges ();
boundary (
  jet   {{ type patch; faces (({idx(1,0,0)} {idx(1,0,1)} {idx(1,1,1)} {idx(1,1,0)})); }}
  open  {{ type patch; faces (({idx(1,1,0)} {idx(1,1,1)} {idx(1,2,1)} {idx(1,2,0)}) ({idx(0,2,0)} {idx(1,2,0)} {idx(1,2,1)} {idx(0,2,1)})); }}
  plate {{ type wall; faces (({idx(0,0,0)} {idx(0,1,0)} {idx(0,1,1)} {idx(0,0,1)}) ({idx(0,1,0)} {idx(0,2,0)} {idx(0,2,1)} {idx(0,1,1)})); }}
  front {{ type wedge; faces (({idx(0,0,0)} {idx(1,0,0)} {idx(1,1,0)} {idx(0,1,0)}) ({idx(0,1,0)} {idx(1,1,0)} {idx(1,2,0)} {idx(0,2,0)})); }}
  back  {{ type wedge; faces (({idx(0,0,1)} {idx(0,1,1)} {idx(1,1,1)} {idx(1,0,1)}) ({idx(0,1,1)} {idx(0,2,1)} {idx(1,2,1)} {idx(1,1,1)})); }}
);
mergePatchPairs ();
""")
Prt_ = 1 / Prt
w("system/controlDict", hdr("dictionary", "controlDict") + f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {A.iters};
deltaT 1; writeControl timeStep; writeInterval {A.iters}; purgeWrite 1; writeFormat ascii; writePrecision 10;
functions {{
  T {{ type scalarTransport; libs (solverFunctionObjects); field T; alphaD {1 / Pr}; alphaDt {Prt_}; nCorr 1;
       schemesField T; writeControl writeTime; }}
}}
""")
w("system/fvSchemes", hdr("dictionary", "fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind;
  div(phi,omega) bounded Gauss upwind; div(phi,T) bounded Gauss linearUpwind grad(T);
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
w("system/fvSolution", hdr("dictionary", "fvSolution") + """
solvers {
  p { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.05; }
  "(U|k|omega|T)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.05; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; residualControl { p 1e-7; U 1e-8; "(k|omega)" 1e-8; } }
relaxationFactors { equations { U 0.9; ".*" 0.8; T 1; } fields { p 1; } }
""")
w("constant/transportProperties", hdr("dictionary", "transportProperties") + f"transportModel Newtonian; nu {nu};\n")
w("constant/turbulenceProperties", hdr("dictionary", "turbulenceProperties") + "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n")
# Jet exit face values: uniform radial cells across the jet; the wedge face centre radius ~ cell centre.
uj = []
for i in range(A.nj):
    r = (i + 0.5) * R / A.nj
    uj.append(-Umax * (1 - r / R) ** (1 / 7))
ulist = "nonuniform List<vector> %d (%s)" % (A.nj, " ".join(f"(0 {u:.8g} 0)" for u in uj))
kin = 1.5 * (0.04 * Ub) ** 2
win = kin**0.5 / (0.09**0.25 * 0.07 * D)
T0 = 300.0


def field(name, cls, dims, internal, jet, open_, plate):
    return hdr(cls, name) + f"""
dimensions {dims};
internalField uniform {internal};
boundaryField {{
  jet {{ {jet} }}
  open {{ {open_} }}
  plate {{ {plate} }}
  front {{ type wedge; }} back {{ type wedge; }}
}}
"""


w("0/U", field("U", "volVectorField", "[0 1 -1 0 0 0 0]", "(0 0 0)", f"type fixedValue; value {ulist};",
                "type pressureInletOutletVelocity; value uniform (0 0 0);", "type noSlip;"))
w("0/p", field("p", "volScalarField", "[0 2 -2 0 0 0 0]", "0", "type zeroGradient;",
                "type totalPressure; p0 uniform 0; value uniform 0;", "type zeroGradient;"))
w("0/k", field("k", "volScalarField", "[0 2 -2 0 0 0 0]", kin, f"type fixedValue; value uniform {kin};",
                f"type inletOutlet; inletValue uniform {kin * 1e-3}; value uniform {kin};", "type fixedValue; value uniform 1e-14;"))
w("0/omega", field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", win, f"type fixedValue; value uniform {win};",
                    f"type inletOutlet; inletValue uniform {win}; value uniform {win};", f"type omegaWallFunction; value uniform {win};"))
w("0/nut", field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", 0, "type calculated; value uniform 0;",
                  "type calculated; value uniform 0;", "type nutLowReWallFunction; value uniform 0;"))
w("0/T", field("T", "volScalarField", "[0 0 0 1 0 0 0]", T0, f"type fixedValue; value uniform {T0};",
                f"type inletOutlet; inletValue uniform {T0}; value uniform {T0};", f"type fixedGradient; gradient uniform {q / k};"))
with open(f"{C}/case.json", "w") as f:
    f.write('{"D": %g, "k": %g, "q": %g, "T0": %g, "Re": %g, "hd": %g}\n' % (D, k, q, T0, A.re, A.hd))
