#!/bin/bash
# Mesh (blockMesh + snappyHexMesh) and run a case from make_case.py in the OpenFOAM v2412 container:
#   docker run --rm -u $(id -u):$(id -g) -v <case>:/case -v <this dir>:/scripts \
#     --entrypoint bash opencfd/openfoam-default:2412 /scripts/run_case.sh [procs]
source /usr/lib/openfoam/openfoam2412/etc/bashrc
set -e
cd /case
np=${1:-6}
if [ ! -f .meshed ]; then
  blockMesh > log.blockMesh
  snappyHexMesh -overwrite > log.snappyHexMesh
  checkMesh > log.checkMesh || true
  touch .meshed
fi
grep -E "cells:|Mesh OK|Failed" log.checkMesh
decomposePar -force > log.decomposePar
mpirun --oversubscribe -np $np simpleFoam -parallel > log.simpleFoam 2>&1
