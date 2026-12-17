#!/usr/bin/env python3
"""OpenFOAM (v2412, simpleFoam / pimpleFoam) cross-check of Boutin et al. 2016, the same geometry as
packages/physics/src/coldplate/cases/boutin2016.ts (6 mm pitch, square corners, half depth + symmetry).

    python3 make_case.py <case dir> [--scale S] [--lpm Q] [--model kOmegaSST|laminar] [--depth half|full]
                                   [--inlet-tube L]

Mesh: one block over the bounding box, uniform cubes of 0.25 mm / S (every breakpoint is a multiple),
then topoSet + subsetMesh keep the fluid; exposed faces become the patch `walls`. Channel flows are
summed over a faceZone per channel at mid-length (x = 93 mm), written by surfaceFieldValue.
--inlet-tube L (mm) sets the inlet tube length (paper 50; longer = a more developed inflow).
Run with run_case.sh inside the opencfd/openfoam-default:2412 container.
"""
import argparse, math, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--scale", type=float, default=1)
ap.add_argument("--lpm", type=float, default=1.8)
ap.add_argument("--model", default="kOmegaSST")
ap.add_argument("--depth", default="half")
ap.add_argument("--inlet-tube", type=float, default=50)
ap.add_argument("--iters", type=int, default=4000)
ap.add_argument("--procs", type=int, default=16)
a = ap.parse_args()

mm = 1e-3
h = 0.25 / a.scale  # mm
tubeIn = a.inlet_tube
x1 = tubeIn; x2 = x1 + 13; x3 = x2 + 60; x4 = x3 + 13; x5 = x4 + 100
Y = 90.0; Zd = 1.0 if a.depth == "half" else 2.0
chans = [(2 + 6 * k, 4 + 6 * k) for k in range(15)]
xMid = (x2 + x3) / 2
nx, ny, nz = round(x5 / h), round(Y / h), round(Zd / h)
Q = a.lpm * 1e-3 / 60
Uin = Q / (5 * mm * 2 * mm)
nu = 1.003e-3 / 998.2
k_in = 1.5 * (0.05 * Uin) ** 2
l_in = 0.07 * 2 * mm  # 7% of the 2 mm depth (the inlet's smaller size)
w_in = math.sqrt(k_in) / (0.09 ** 0.25 * l_in)

os.makedirs(f"{a.case}/system", exist_ok=True)
os.makedirs(f"{a.case}/constant", exist_ok=True)
os.makedirs(f"{a.case}/0", exist_ok=True)

def hdr(cls, obj, loc=None):
    return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n%s    object %s;\n}\n" %
            (cls, f'    location "{loc}";\n' if loc else "", obj))

def w(path, text):
    with open(f"{a.case}/{path}", "w") as f:
        f.write(text)

w("system/blockMeshDict", hdr("dictionary", "blockMeshDict") + f"""
scale {mm};
vertices ( (0 0 0) ({x5} 0 0) ({x5} {Y} 0) (0 {Y} 0) (0 0 {Zd}) ({x5} 0 {Zd}) ({x5} {Y} {Zd}) (0 {Y} {Zd}) );
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
boundary (
  inlet {{ type patch; faces ((0 4 7 3)); }}
  outlet {{ type patch; faces ((1 2 6 5)); }}
  top {{ type {"symmetryPlane" if a.depth == "half" else "wall"}; faces ((4 5 6 7)); }}
  walls {{ type wall; faces ((0 3 2 1) (0 1 5 4) (3 7 6 2)); }}
);
""")

# Fluid boxes (mm), slightly padded so cell centres on the boundary are unambiguous.
e = 1e-6
boxes = [(0, x1, 0, 5), (x1, x2, 0, Y), (x3, x4, 0, Y), (x4, x5, Y - 5, Y)] + [(x2, x3, c0, c1) for c0, c1 in chans]
# topoSet coordinates are in metres (blockMesh's `scale` does not apply).
sel = "\n".join(f"  {{ name fluid; type cellSet; action {'new' if i == 0 else 'add'}; source boxToCell; box ({(b[0]-e)*mm} {(b[2]-e)*mm} -1) ({(b[1]+e)*mm} {(b[3]+e)*mm} 10); }}" for i, b in enumerate(boxes))
fz = "\n".join(
    f"""  {{ name ch{k+1}f; type faceSet; action new; source boxToFace; box ({(xMid-h/4)*mm} {c0*mm} -1) ({(xMid+h/4)*mm} {c1*mm} 10); }}
  {{ name ch{k+1}; type faceZoneSet; action new; source setToFaceZone; faceSet ch{k+1}f; }}"""
    for k, (c0, c1) in enumerate(chans))
w("system/topoSetDict.fluid", hdr("dictionary", "topoSetDict") + "actions (\n" + sel + "\n);\n")
w("system/topoSetDict.zones", hdr("dictionary", "topoSetDict") + "actions (\n" + fz + "\n);\n")

turb = a.model != "laminar"
w("constant/transportProperties", hdr("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu:.6e};\n")
w("constant/turbulenceProperties", hdr("dictionary", "turbulenceProperties") +
  (f"simulationType RAS;\nRAS {{ RASModel {a.model}; turbulence on; printCoeffs on; }}\n" if turb else "simulationType laminar;\n"))

symm = "symmetryPlane" if a.depth == "half" else None
def field(name, cls, dim, internal, inlet, outlet, wall):
    top = f"top {{ type symmetryPlane; }}" if symm else f"top {{ {wall} }}"
    return hdr(cls, name, "0") + f"""dimensions {dim};
internalField uniform {internal};
boundaryField {{
  inlet {{ {inlet} }}
  outlet {{ {outlet} }}
  walls {{ {wall} }}
  {top}
}}
"""
w("0/U", field("U", "volVectorField", "[0 1 -1 0 0 0 0]", "(0 0 0)", f"type fixedValue; value uniform ({Uin} 0 0);",
               "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "type noSlip;"))
w("0/p", field("p", "volScalarField", "[0 2 -2 0 0 0 0]", "0", "type zeroGradient;",
               "type fixedValue; value uniform 0;", "type zeroGradient;"))
if turb:
    w("0/k", field("k", "volScalarField", "[0 2 -2 0 0 0 0]", k_in, f"type fixedValue; value uniform {k_in};",
                   f"type inletOutlet; inletValue uniform {k_in}; value uniform {k_in};", f"type kqRWallFunction; value uniform {k_in};"))
    w("0/omega", field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", w_in, f"type fixedValue; value uniform {w_in};",
                       f"type inletOutlet; inletValue uniform {w_in}; value uniform {w_in};", f"type omegaWallFunction; value uniform {w_in};"))
    w("0/nut", field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", 0, "type calculated; value uniform 0;",
                     "type calculated; value uniform 0;", "type nutUSpaldingWallFunction; value uniform 0;"))

fo = "\n".join(f"""  ch{k+1} {{ type surfaceFieldValue; libs (fieldFunctionObjects); writeControl timeStep; writeInterval 50;
    log false; writeFields false; regionType faceZone; name ch{k+1}; operation sum; fields (phi); }}""" for k in range(15))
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
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);
  turbulence bounded Gauss limitedLinear 1; div(phi,k) $turbulence; div(phi,omega) $turbulence;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
w("system/fvSolution", hdr("dictionary", "fvSolution") + """
solvers {
  p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; }
  "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; residualControl { p 1e-6; U 1e-7; "(k|omega)" 1e-7; } }
relaxationFactors { equations { U 0.9; ".*" 0.7; } }
""")
w("system/decomposeParDict", hdr("dictionary", "decomposeParDict") + f"numberOfSubdomains {a.procs};\nmethod scotch;\n")
with open(f"{a.case}/case.txt", "w") as f:
    f.write(f"scale {a.scale} h {h} mm, grid {nx}x{ny}x{nz}, Uin {Uin:.4f} m/s, nu {nu:.4e}, k {k_in:.4e}, omega {w_in:.4e}, model {a.model}, depth {a.depth}, inlet tube {tubeIn} mm\n")
print(open(f"{a.case}/case.txt").read().strip())
