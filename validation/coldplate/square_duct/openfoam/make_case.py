#!/usr/bin/env python3
"""OpenFOAM (v2412) references for rung 19: developed turbulent flow in a square duct, one quadrant
(0 < y, z < h = 1; walls y = 0 and z = 0, symmetryPlane at y = h and z = h), one cyclic streamwise
cell, simpleFoam driven by fvOptions meanVelocityForce (U_b = 1, nu = 2 h U_b / Re_b).

Models: kOmegaSST (linear; wall-resolved grid, nutUSpaldingWallFunction), and the stock models
that produce the corner secondary flow: ShihQuadraticKE and LienCubicKE (non-linear k-epsilon) and
LRR / SSG (Reynolds stress), all with high-Re wall functions on a grid whose first cell sits in the log layer.

    python3 make_case.py <case dir> --model kOmegaSST --re 17800 --n 64 --grade 60
    docker run --rm -u $(id -u):$(id -g) -v <case>:/case --entrypoint bash opencfd/openfoam-default:2412 \\
      -c "source /usr/lib/openfoam/openfoam2412/etc/bashrc && cd /case && blockMesh > log.blockMesh && simpleFoam > log.simpleFoam && postProcess -func writeCellCentres -latestTime > log.cc"
    python3 post.py <case dir> <dns.dat>
"""
import argparse, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--model", default="kOmegaSST")
ap.add_argument("--re", type=float, default=17800)
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--grade", type=float, default=60.0, help="last/first cell size along each wall-normal axis")
ap.add_argument("--iters", type=int, default=6000)
A = ap.parse_args()
C = A.case
for d in ("system", "constant", "0"):
    os.makedirs(f"{C}/{d}", exist_ok=True)
nu = 2.0 / A.re
dx = 0.05
RSM = A.model in ("LRR", "SSG")
LOWRE = A.model == "kOmegaSST"


def hdr(cls, obj):
    return "FoamFile { version 2.0; format ascii; class %s; object %s; }\n" % (cls, obj)


def w(path, s):
    with open(f"{C}/{path}", "w") as f:
        f.write(s)


g = A.grade
w("system/blockMeshDict", hdr("dictionary", "blockMeshDict") + f"""
convertToMeters 1;
vertices ( (0 0 0) ({dx} 0 0) ({dx} 1 0) (0 1 0) (0 0 1) ({dx} 0 1) ({dx} 1 1) (0 1 1) );
blocks ( hex (0 1 2 3 4 5 6 7) (1 {A.n} {A.n}) simpleGrading (1 {g} {g}) );
edges ();
boundary (
  in  {{ type cyclic; neighbourPatch out; faces ((0 4 7 3)); }}
  out {{ type cyclic; neighbourPatch in;  faces ((1 2 6 5)); }}
  wallY {{ type wall; faces ((0 1 5 4)); }}
  wallZ {{ type wall; faces ((0 3 2 1)); }}
  symY {{ type symmetryPlane; faces ((3 7 6 2)); }}
  symZ {{ type symmetryPlane; faces ((4 5 6 7)); }}
);
""")
w("system/controlDict", hdr("dictionary", "controlDict") + f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {A.iters};
deltaT 1; writeControl timeStep; writeInterval {A.iters}; purgeWrite 1; writeFormat ascii; writePrecision 10;
""")
div_extra = "div((nuEff*dev2(T(grad(U))))) Gauss linear; div((nu*dev2(T(grad(U))))) Gauss linear; div(nonlinearStress) Gauss linear; div(R) Gauss linear; div(phi,R) bounded Gauss upwind;"
w("system/fvSchemes", hdr("dictionary", "fvSchemes") + f"""
ddtSchemes {{ default steadyState; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind;
  div(phi,omega) bounded Gauss upwind; div(phi,epsilon) bounded Gauss upwind; {div_extra} }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
""")
w("system/fvSolution", hdr("dictionary", "fvSolution") + f"""
solvers {{
  p {{ solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.01; }}
  "(U|k|omega|epsilon|R)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.05; }}
}}
SIMPLE {{ nNonOrthogonalCorrectors 0; consistent yes; pRefCell 0; pRefValue 0;
  residualControl {{ p 1e-8; U 1e-9; "(k|omega|epsilon|R)" 1e-9; }} }}
relaxationFactors {{ equations {{ U 0.9; ".*" {0.5 if RSM else 0.8}; }} fields {{ p 1; }} }}
""")
w("system/fvOptions", hdr("dictionary", "fvOptions") + """
momentumSource { type meanVelocityForce; selectionMode all; fields (U); Ubar (1 0 0); relaxation 1; }
""")
w("constant/transportProperties", hdr("dictionary", "transportProperties") + f"transportModel Newtonian; nu {nu};\n")
w("constant/turbulenceProperties", hdr("dictionary", "turbulenceProperties") + f"simulationType RAS; RAS {{ RASModel {A.model}; turbulence on; printCoeffs on; }}\n")
k0 = 1.5 * 0.05**2
eps0 = 0.09**0.75 * k0**1.5 / 0.1
om0 = k0**0.5 / (0.09**0.25 * 0.1)


def field(name, cls, internal, wall, extra=""):
    return hdr(cls, name) + f"""
dimensions {{dims}};
internalField uniform {internal};
boundaryField {{
  in {{ type cyclic; }} out {{ type cyclic; }}
  "wall.*" {{ {wall} }}
  "sym.*" {{ type symmetryPlane; }}
  {extra}
}}
"""


dims = {"U": "[0 1 -1 0 0 0 0]", "p": "[0 2 -2 0 0 0 0]", "k": "[0 2 -2 0 0 0 0]", "epsilon": "[0 2 -3 0 0 0 0]",
        "omega": "[0 0 -1 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]", "R": "[0 2 -2 0 0 0 0]"}
w("0/U", field("U", "volVectorField", "(1 0 0)", "type noSlip;").replace("{dims}", dims["U"]))
w("0/p", field("p", "volScalarField", "0", "type zeroGradient;").replace("{dims}", dims["p"]))
if LOWRE:
    w("0/k", field("k", "volScalarField", k0, "type fixedValue; value uniform 1e-12;").replace("{dims}", dims["k"]))
    w("0/omega", field("omega", "volScalarField", om0, f"type omegaWallFunction; value uniform {om0};").replace("{dims}", dims["omega"]))
    w("0/nut", field("nut", "volScalarField", 0, "type nutUSpaldingWallFunction; value uniform 0;").replace("{dims}", dims["nut"]))
else:
    w("0/k", field("k", "volScalarField", k0, f"type kqRWallFunction; value uniform {k0};").replace("{dims}", dims["k"]))
    w("0/epsilon", field("epsilon", "volScalarField", eps0, f"type epsilonWallFunction; value uniform {eps0};").replace("{dims}", dims["epsilon"]))
    w("0/nut", field("nut", "volScalarField", 0, "type nutkWallFunction; value uniform 0;").replace("{dims}", dims["nut"]))
    if RSM:
        r = 2 / 3 * k0
        w("0/R", field("R", "volSymmTensorField", f"({r} 0 0 {r} 0 {r})", f"type kqRWallFunction; value uniform ({r} 0 0 {r} 0 {r});").replace("{dims}", dims["R"]))
