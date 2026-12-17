#!/bin/bash
# Mesh (plot3dToFoam on TMR's grid, empty / inlet / outlet patches) and run a case from make_case.py
# in the OpenFOAM v2412 container (see make_case.py).
source /usr/lib/openfoam/openfoam2412/etc/bashrc
set -e
cd /case
np=${1:-6}
if [ ! -f .meshed ]; then
  plot3dToFoam -noBlank backstep5_1levdn.p3dfmt > log.p3d
  topoSet > log.topoSet
  createPatch -overwrite > log.createPatch
  renumberMesh -overwrite > log.renumber
  touch .meshed
fi
decomposePar -force > log.decomposePar
mpirun --oversubscribe -np $np simpleFoam -parallel > log.simpleFoam 2>&1
reconstructPar -latestTime > log.reconstructPar
