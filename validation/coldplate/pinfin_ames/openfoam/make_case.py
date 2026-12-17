#!/usr/bin/env python3
"""Body-fitted OpenFOAM (v2412) cross-check of the Ames pin-fin array (run_pinfin.ts): same domain
(X/D -10 .. 32.5, one half pitch between symmetry planes through the pin centres, H = 2 D), D = 1,
V_BG = 1, nu = 1 / Re_D. Background block mesh of cubes D/n, snappyHexMesh snapped to the eight
cylinders (one surface refinement level, no prism layers: wall functions, as the GPU solver uses).
Isothermal: f only (dp between the sections X/D -5 and 22.5, and between the sections half way between
rows).

    python3 make_case.py <case dir> [--re 10000] [--n 16] [--procs 6] [--iters 3000] [--model kOmegaSST]
Run with run_case.sh in the opencfd/openfoam-default:2412 container.
"""
import argparse, math, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--re", type=float, default=10000)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--model", default="kOmegaSST")
ap.add_argument("--transient", type=float, default=0, help="URANS with pimpleFoam at this maximum time step (D / V_BG units; adjustable at Co 0.9); --iters is then the end time")
ap.add_argument("--level", type=int, default=1, help="snappyHexMesh refinement level at the pins (1: D/h 2n at the wall)")
ap.add_argument("--nosnap", action="store_true", help="castellated (staircase) pins: the stair-step geometry test")
a = ap.parse_args()

D, P, H, NR = 1.0, 2.5, 2.0, 8
W = P / 2
xIn, xOut = -10.0, 32.5
VBG = 1.0
V0 = (P - D) / P * VBG
nu = VBG * D / a.re
I = 0.05
k_in = 1.5 * (I * VBG) ** 2
eps = 0.09 ** 0.75 * k_in ** 1.5 / (0.1 * 0.42 * 2 * H)
w_in = eps / (0.09 * k_in)
h = D / a.n
nx, ny, nz = round((xOut - xIn) / h), round(W / h), round(H / h)
C = a.case
for d in ("system", "constant", "0", "constant/triSurface"):
    os.makedirs(f"{C}/{d}", exist_ok=True)

def hdr(cls, obj, loc=None):
    return "FoamFile { version 2.0; format ascii; class %s; %sobject %s; }\n" % (cls, f'location "{loc}"; ' if loc else "", obj)

def w(path, text):
    open(f"{C}/{path}", "w").write(text)

w("system/blockMeshDict", hdr("dictionary", "blockMeshDict") + f"""
vertices ( ({xIn} 0 0) ({xOut} 0 0) ({xOut} {W} 0) ({xIn} {W} 0) ({xIn} 0 {H}) ({xOut} 0 {H}) ({xOut} {W} {H}) ({xIn} {W} {H}) );
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
boundary (
  inlet {{ type patch; faces ((0 4 7 3)); }}
  outlet {{ type patch; faces ((1 2 6 5)); }}
  symLo {{ type symmetryPlane; faces ((0 1 5 4)); }}
  symHi {{ type symmetryPlane; faces ((3 7 6 2)); }}
  endwalls {{ type wall; faces ((0 3 2 1) (4 5 6 7)); }}
);
""")
pins = [(r * P, W if r % 2 else 0.0) for r in range(NR)]
geo = "\n".join(f"  pin{r} {{ type searchableCylinder; point1 ({x} {y} -1); point2 ({x} {y} {H + 1}); radius {D / 2}; }}" for r, (x, y) in enumerate(pins))
ref = "\n".join(f"    pin{r} {{ level ({a.level} {a.level}); patchInfo {{ type wall; inGroups (pins); }} }}" for r in range(NR))
w("system/snappyHexMeshDict", hdr("dictionary", "snappyHexMeshDict") + f"""
castellatedMesh true; snap {"false" if a.nosnap else "true"}; addLayers false;
geometry {{
{geo}
}}
castellatedMeshControls {{
  maxLocalCells 5000000; maxGlobalCells 50000000; minRefinementCells 0; nCellsBetweenLevels 3;
  maxLoadUnbalance 0.1; resolveFeatureAngle 30; allowFreeStandingZoneFaces true;
  features ();
  refinementSurfaces {{
{ref}
  }}
  refinementRegions {{}}
  locationInMesh ({xIn + 0.37} {W / 2 + 0.013} {H / 2 + 0.011});
}}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5; nFeatureSnapIter 10;
  implicitFeatureSnap true; explicitFeatureSnap false; multiRegionFeatureSnap false; }}
addLayersControls {{ relativeSizes true; layers {{}}; expansionRatio 1.2; finalLayerThickness 0.5; minThickness 0.1;
  nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
  maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50; }}
meshQualityControls {{ maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13;
  minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01;
  minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; relaxed {{ maxNonOrtho 75; }} }}
mergeTolerance 1e-6;
""")
turb = a.model != "laminar"
w("constant/transportProperties", hdr("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu:.8e};\n")
w("constant/turbulenceProperties", hdr("dictionary", "turbulenceProperties") +
  (f"simulationType RAS;\nRAS {{ RASModel {a.model}; turbulence on; printCoeffs on; }}\n" if turb else "simulationType laminar;\n"))

def field(name, cls, dim, internal, inlet, outlet, wall):
    return hdr(cls, name, "0") + f"""dimensions {dim};
internalField uniform {internal};
boundaryField {{
  inlet {{ {inlet} }}
  outlet {{ {outlet} }}
  "(endwalls|pins|pin.*)" {{ {wall} }}
  "sym.*" {{ type symmetryPlane; }}
}}
"""
w("0/U", field("U", "volVectorField", "[0 1 -1 0 0 0 0]", f"({V0} 0 0)", f"type fixedValue; value uniform ({V0} 0 0);",
               "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "type noSlip;"))
w("0/p", field("p", "volScalarField", "[0 2 -2 0 0 0 0]", "0", "type zeroGradient;", "type fixedValue; value uniform 0;", "type zeroGradient;"))
if turb:
    w("0/k", field("k", "volScalarField", "[0 2 -2 0 0 0 0]", k_in, f"type fixedValue; value uniform {k_in};",
                   f"type inletOutlet; inletValue uniform {k_in}; value uniform {k_in};", f"type kqRWallFunction; value uniform {k_in};"))
    w("0/omega", field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", w_in, f"type fixedValue; value uniform {w_in};",
                       f"type inletOutlet; inletValue uniform {w_in}; value uniform {w_in};", f"type omegaWallFunction; value uniform {w_in};"))
    w("0/nut", field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", 0, "type calculated; value uniform 0;",
                     "type calculated; value uniform 0;", "type nutUSpaldingWallFunction; value uniform 0;"))

planes = [("pA", -5.0), ("pB", 22.5)] + [(f"m{r}", (r - 0.5) * P) for r in range(NR + 1)]
fo = "\n".join(f"""  {nm} {{ type surfaceFieldValue; libs (fieldFunctionObjects); writeControl timeStep; writeInterval 100; log false;
    writeFields false; regionType sampledSurface; name {nm}; sampledSurfaceDict {{ type cuttingPlane; planeType pointAndNormal;
    pointAndNormalDict {{ point ({x} 0 0); normal (1 0 0); }} interpolate false; }} operation areaAverage; fields (p); }}""" for nm, x in planes)
w("system/controlDict", hdr("dictionary", "controlDict") + f"""
application simpleFoam;
startFrom latestTime; startTime 0; stopAt endTime; endTime {a.iters}; deltaT 1;
writeControl timeStep; writeInterval 1000; purgeWrite 2; writeFormat binary; writePrecision 8;
timeFormat general; timePrecision 6; runTimeModifiable true;
functions {{
{fo}
}}
""")
w("system/fvSchemes", hdr("dictionary", "fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; limited cellLimited Gauss linear 1; grad(U) $limited; grad(k) $limited; grad(omega) $limited; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind limited;
  div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; }
""")
w("system/fvSolution", hdr("dictionary", "fvSolution") + """
solvers {
  p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; }
  "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-5; U 1e-6; "(k|omega)" 1e-6; } }
relaxationFactors { equations { U 0.8; ".*" 0.6; } }
""")
if a.transient > 0:
    # URANS (pimpleFoam, PISO-like: one outer corrector, two pressure correctors, backward in time),
    # the same function objects written every 10 steps: the array f is their time mean.
    w("system/controlDict", open(f"{C}/system/controlDict").read().replace("application simpleFoam;", "application pimpleFoam;")
      .replace("deltaT 1;", f"deltaT {a.transient}; adjustTimeStep yes; maxCo 0.9; maxDeltaT {a.transient};")
      .replace("writeControl timeStep; writeInterval 1000;", "writeControl runTime; writeInterval 25;")
      .replace("writeControl timeStep; writeInterval 100;", "writeControl timeStep; writeInterval 10;"))
    w("system/fvSchemes", open(f"{C}/system/fvSchemes").read().replace("ddtSchemes { default steadyState; }", "ddtSchemes { default backward; }")
      .replace("div(phi,U) bounded Gauss linearUpwind limited;", "div(phi,U) Gauss linearUpwind limited;")
      .replace("div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind;", "div(phi,k) Gauss upwind; div(phi,omega) Gauss upwind;"))
    w("system/fvSolution", hdr("dictionary", "fvSolution") + """
solvers {
  p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.05; }
  pFinal { $p; relTol 0; }
  "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.1; }
  "(U|k|omega)Final" { $U; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; }
relaxationFactors { equations { ".*" 1; } }
""")
w("system/decomposeParDict", hdr("dictionary", "decomposeParDict") + f"numberOfSubdomains {a.procs};\nmethod scotch;\n")
w("case.txt", f"Re {a.re} D/h {a.n} background {nx}x{ny}x{nz}, V0 {V0}, nu {nu:.3e}, k {k_in:.4e}, omega {w_in:.4e}, model {a.model}{' staircase' if a.nosnap else ''}\n")
print(open(f"{C}/case.txt").read().strip())
