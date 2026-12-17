#!/bin/bash
# Mesh and run a case made by make_case.py, in the official OpenFOAM v2412 container:
#   docker run --rm -u $(id -u):$(id -g) -v <case>:/case -v <this dir>:/scripts \
#     --entrypoint bash opencfd/openfoam-default:2412 /scripts/run_case.sh [procs] [solver]
source /usr/lib/openfoam/openfoam2412/etc/bashrc
set -e
cd /case
np=${1:-16}; solver=${2:-simpleFoam}
if [ ! -f .meshed ]; then
  blockMesh > log.blockMesh
  cp system/topoSetDict.fluid system/topoSetDict && topoSet > log.topoSet.fluid
  subsetMesh fluid -patch walls -overwrite > log.subsetMesh
  cp system/topoSetDict.zones system/topoSetDict && topoSet > log.topoSet.zones
  rm -rf 0/polyMesh constant/polyMesh/sets
  checkMesh > log.checkMesh || true
  touch .meshed
fi
grep -E "cells:|Mesh OK|Failed" log.checkMesh
rm -rf processor*
decomposePar -force > log.decomposePar
mpirun --oversubscribe -np $np $solver -parallel > log.$solver 2>&1
reconstructPar -latestTime > log.reconstructPar || true
