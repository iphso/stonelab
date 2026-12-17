#!/usr/bin/env python3
"""OpenFOAM (v2412) reference for the square cylinder array: Stokes flow across one doubly periodic cell
(L = 1, cylinder radius a = sqrt(c / pi) at the centre) on a body-fitted O-grid (four blockMesh blocks
between the cylinder and the cell sides, arc edges), cyclic x and y sides, laminar simpleFoam driven by
fvOptions meanVelocityForce. meanVelocityForce holds the fluid-volume-averaged velocity, so Ubar =
U_s / (1 - c) for a superficial velocity U_s; the drag per cylinder is F = G L^2 with G its pressure
gradient (written to <time>/uniform/gradient... and the log).

    python3 make_case.py <case dir> --c 0.3 --n 64
    docker run --rm -u $(id -u):$(id -g) -v <case>:/case --entrypoint bash opencfd/openfoam-default:2412 \\
      -c "source /usr/lib/openfoam/openfoam2412/etc/bashrc && cd /case && blockMesh > log.blockMesh && simpleFoam > log.simpleFoam"
    grep "pressure gradient" <case>/log.simpleFoam | tail -1     # F / (mu U_s) = G L^2 / (nu U_s)
"""
import argparse, math, os

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--c", type=float, default=0.3)
ap.add_argument("--n", type=int, default=64, help="cells along each cell side (per block, tangential)")
ap.add_argument("--iters", type=int, default=4000)
A = ap.parse_args()
C = A.case
for d in ("system", "constant", "0"):
    os.makedirs(f"{C}/{d}", exist_ok=True)
a = math.sqrt(A.c / math.pi)
ctr = 0.5
dd = a / math.sqrt(2)
nu, Us = 1.0, 1e-3
Ubar = Us / (1 - A.c)
# Radial cells: the gap from the cylinder to the cell corner, graded towards the cylinder.
nr = max(8, round(A.n * (math.sqrt(2) * 0.5 - a) / 1.0 * 1.2))
dz = 1.0 / A.n
pts = [(ctr - dd, ctr - dd), (ctr + dd, ctr - dd), (ctr + dd, ctr + dd), (ctr - dd, ctr + dd), (0, 0), (1, 0), (1, 1), (0, 1)]
verts = [(x, y, 0) for x, y in pts] + [(x, y, dz) for x, y in pts]


def hdr(cls, obj):
    return "FoamFile { version 2.0; format ascii; class %s; object %s; }\n" % (cls, obj)


def w(path, text):
    open(f"{C}/{path}", "w").write(text)


# Blocks (square side -> cylinder): bottom (4 5 1 0), right (5 6 2 1), top (6 7 3 2), left (7 4 0 3).
quads = [(4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)]
g = 0.15  # last radial cell / first (towards the cylinder)
blocks = "\n".join(f" hex ({q[0]} {q[1]} {q[2]} {q[3]} {q[0]+8} {q[1]+8} {q[2]+8} {q[3]+8}) ({A.n} {nr} 1) simpleGrading (1 {g} 1)" for q in quads)
arcs = []
for (i, j), ang in zip([(0, 1), (1, 2), (2, 3), (3, 0)], [270, 0, 90, 180]):
    px, py = ctr + a * math.cos(math.radians(ang)), ctr + a * math.sin(math.radians(ang))
    arcs.append(f" arc {i} {j} ({px:.12f} {py:.12f} 0)")
    arcs.append(f" arc {i+8} {j+8} ({px:.12f} {py:.12f} {dz})")
side = lambda i, j: f"({i} {j} {j+8} {i+8})"
w("system/blockMeshDict", hdr("dictionary", "blockMeshDict") + f"""convertToMeters 1;
vertices ({' '.join(f'({x:.12f} {y:.12f} {z})' for x, y, z in verts)});
blocks (
{blocks}
);
edges (
{chr(10).join(arcs)}
);
boundary (
 cylinder {{ type wall; faces ({side(0,1)} {side(1,2)} {side(2,3)} {side(3,0)}); }}
 bottom {{ type cyclic; neighbourPatch top; faces ({side(4,5)}); }}
 top {{ type cyclic; neighbourPatch bottom; faces ({side(6,7)}); }}
 right {{ type cyclic; neighbourPatch left; faces ({side(5,6)}); }}
 left {{ type cyclic; neighbourPatch right; faces ({side(7,4)}); }}
 frontAndBack {{ type empty; faces ({' '.join(f'({q[0]} {q[3]} {q[2]} {q[1]})' for q in quads)} {' '.join(f'({q[0]+8} {q[1]+8} {q[2]+8} {q[3]+8})' for q in quads)}); }}
);
""")
w("system/controlDict", hdr("dictionary", "controlDict") + f"""application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {A.iters}; deltaT 1;
writeControl timeStep; writeInterval {A.iters}; writeFormat ascii; writePrecision 12; timeFormat general;
""")
w("system/fvSchemes", hdr("dictionary", "fvSchemes") + """ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }
""")
w("system/fvSolution", hdr("dictionary", "fvSolution") + """solvers { p { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0.01; }
 U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-13; relTol 0.1; } }
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; pRefCell 0; pRefValue 0; residualControl { p 1e-10; U 1e-11; } }
relaxationFactors { equations { U 0.9; } }
""")
w("system/fvOptions", hdr("dictionary", "fvOptions") + f"""momentumSource {{ type meanVelocityForce; selectionMode all; fields (U); Ubar ({Ubar:.12e} 0 0); }}
""")
w("constant/transportProperties", hdr("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu};\n")
w("constant/momentumTransport", hdr("dictionary", "momentumTransport") + "simulationType laminar;\n")
w("constant/turbulenceProperties", hdr("dictionary", "turbulenceProperties") + "simulationType laminar;\n")
cyc = "".join(f" {p} {{ type cyclic; }}\n" for p in ("bottom", "top", "left", "right"))
w("0/U", hdr("volVectorField", "U") + f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform ({Ubar} 0 0);\nboundaryField {{\n cylinder {{ type noSlip; }}\n{cyc} frontAndBack {{ type empty; }}\n}}\n")
w("0/p", hdr("volScalarField", "p") + f"dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField {{\n cylinder {{ type zeroGradient; }}\n{cyc} frontAndBack {{ type empty; }}\n}}\n")
print(f"{C}: c {A.c} a {a:.6f} n {A.n} nr {nr}, U_s {Us}, Ubar {Ubar:.6e}; F/(mu U_s) = G / {nu * Us}")
