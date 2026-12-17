#!/usr/bin/env python3
"""OpenFOAM (v2412) cross-check of rung 16 on NASA TMR's own backward-facing-step grid: kOmegaSST
(Menter 2003, OpenFOAM's), wall functions (nutUSpalding / omegaWallFunction / kqRWallFunction, which
are the laminar laws at the grid's y+ ~ 1), steady SIMPLE, linearUpwind U, upwind k and omega.

Grid: TMR's backstep5_1levdn (the second-finest of the family, the grid of TMR's CFL3D SST reference
files in ..), plot3d format, from https://github.com/TMBWG/turbmodels (Backstep_grids/
backstep5_1levdn.p3dfmt.gz; gunzip it into the case directory). 2-D, one cell thick.

    python3 make_case.py <case dir> [--procs 6] [--iters 20000]
    docker run --rm -u $(id -u):$(id -g) -v <case>:/case -v <this dir>:/scripts \\
      --entrypoint bash opencfd/openfoam-default:2412 /scripts/run_case.sh [procs]
    python3 bfs_post.py <case dir> 1.0145

Inflow as this solver's runner (run_bfs_turb.ts): uniform 0.95 at x/H -130, which gives Uref 1.0145
at x/H -4 (the post-processing normalises by it), TMR's inflow turbulence (Tu 0.061% of the inflow,
omega from nu_t / nu 0.009); the interior starts turbulent (Tu 3%, nu_t / nu ~ 100) so the long
upstream boundary layer is turbulent from the start (see ../README.md, "Initial field"). Re_H 36 000.
SIMPLE needs heavy relaxation here (p 0.3, U 0.7, k / omega 0.5) and ~15 000 iterations: the
reattachment drifts long after the residuals look settled (6.99 at 5 000, 6.15 at 8 000, 6.42 at
16 500).
"""
import argparse, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--iters", type=int, default=20000)
a = ap.parse_args()
C = a.case
for d in ("system", "constant", "0"):
    os.makedirs(f"{C}/{d}", exist_ok=True)

nu = 1 / 36000
Uin = 0.95
kin = 1.5 * (0.00061 * Uin) ** 2  # TMR: Tu 0.061 % of the inflow
win = kin / (0.009 * nu)
k0 = 1.5 * (0.03 * Uin) ** 2  # turbulent start: Tu 3 %
w0 = k0 / (100 * nu)


def hdr(cls, obj, loc=None):
    return "FoamFile { version 2.0; format ascii; class %s; %sobject %s; }\n" % (cls, f'location "{loc}"; ' if loc else "", obj)


def w(path, text):
    open(f"{C}/{path}", "w").write(text)


w("system/controlDict", hdr("dictionary", "controlDict") + f"""application simpleFoam;
startFrom latestTime; startTime 0; stopAt endTime; endTime {a.iters}; deltaT 1;
writeControl timeStep; writeInterval 2000; purgeWrite 2; writeFormat binary; writePrecision 10; timeFormat general; runTimeModifiable true;
functions {{
 wss {{ type wallShearStress; libs (fieldFunctionObjects); patches (defaultFaces); writeControl writeTime; log false; }}
 wall {{ type surfaces; libs (sampling); writeControl timeStep; writeInterval 500; surfaceFormat raw; fields (wallShearStress p);
   surfaces {{ lower {{ type patch; patches (defaultFaces); interpolate false; }} }} }}
}}
""")
w("system/fvSchemes", hdr("dictionary", "fvSchemes") + """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);
  div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
w("system/fvSolution", hdr("dictionary", "fvSolution") + """solvers {
  p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-9; relTol 0.05; maxIter 100; }
  "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent no; residualControl { p 1e-7; U 1e-8; "(k|omega)" 1e-8; } }
relaxationFactors { fields { p 0.3; } equations { U 0.7; ".*" 0.5; } }
""")
# plot3dToFoam puts every boundary face in defaultFaces: the z faces become empty, the x = -130 and
# x = 50 faces the inlet and outlet; the rest (both channel walls and the step) stay walls.
w("system/topoSetDict", hdr("dictionary", "topoSetDict") + """actions (
 { name fb; type faceSet; action new; source patchToFace; patch defaultFaces; }
 { name fb; type faceSet; action subset; source normalToFace; normal (0 1 0); cos 0.99; }
 { name fb2; type faceSet; action new; source patchToFace; patch defaultFaces; }
 { name fb2; type faceSet; action subset; source normalToFace; normal (0 -1 0); cos 0.99; }
 { name fb; type faceSet; action add; source faceToFace; set fb2; }
 { name in; type faceSet; action new; source patchToFace; patch defaultFaces; }
 { name in; type faceSet; action subset; source boxToFace; box (-131 -2 -1) (-129.9999 1 10); }
 { name out; type faceSet; action new; source patchToFace; patch defaultFaces; }
 { name out; type faceSet; action subset; source boxToFace; box (49.9999 -2 -1) (51 1 10); }
);
""")
w("system/createPatchDict", hdr("dictionary", "createPatchDict") + """pointSync false;
patches (
 { name frontAndBack; patchInfo { type empty; } constructFrom set; set fb; }
 { name inlet; patchInfo { type patch; } constructFrom set; set in; }
 { name outlet; patchInfo { type patch; } constructFrom set; set out; }
);
""")
w("system/decomposeParDict", hdr("dictionary", "decomposeParDict") + f"numberOfSubdomains {a.procs};\nmethod scotch;\n")
w("constant/transportProperties", hdr("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu:.10e};\n")
w("constant/turbulenceProperties", hdr("dictionary", "turbulenceProperties") + "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n")


def field(name, cls, dim, internal, inlet, outlet, wall):
    return hdr(cls, name, "0") + f"""dimensions {dim};
internalField uniform {internal};
boundaryField {{
 inlet {{ {inlet} }}
 outlet {{ {outlet} }}
 defaultFaces {{ {wall} }}
 frontAndBack {{ type empty; }}
}}
"""


w("0/U", field("U", "volVectorField", "[0 1 -1 0 0 0 0]", f"({Uin} 0 0)", f"type fixedValue; value uniform ({Uin} 0 0);",
               "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "type noSlip;"))
w("0/p", field("p", "volScalarField", "[0 2 -2 0 0 0 0]", 0, "type zeroGradient;", "type fixedValue; value uniform 0;", "type zeroGradient;"))
w("0/k", field("k", "volScalarField", "[0 2 -2 0 0 0 0]", k0, f"type fixedValue; value uniform {kin};",
               f"type inletOutlet; inletValue uniform {kin}; value uniform {kin};", "type kqRWallFunction; value uniform 1e-12;"))
w("0/omega", field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", w0, f"type fixedValue; value uniform {win};",
                   f"type inletOutlet; inletValue uniform {win}; value uniform {win};", f"type omegaWallFunction; value uniform {w0};"))
w("0/nut", field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", 0, "type calculated; value uniform 0;",
                 "type calculated; value uniform 0;", "type nutUSpaldingWallFunction; value uniform 0;"))
print(f"{C}: nu {nu:.4e}, inlet k {kin:.4e} omega {win:.4f}, initial k {k0:.4e} omega {w0:.4f}; put backstep5_1levdn.p3dfmt here")
