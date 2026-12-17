#!/usr/bin/env bash
# Regenerate the OpenMC reference for StoneLab's example blanket and its neutpacks (run.py's steps).
#   validation/neutron_example/run.sh [step ...]       default: params ce fill photon mg export points summary
# Needs an OpenMC 0.15+ docker image ($OPENMC_IMAGE, default openmc/openmc:latest; the script is run with
# $OPENMC_PYTHON, default python3: set OPENMC_PYTHON= for an image whose entrypoint is already python)
# and an ENDF/B-VIII.0 HDF5 library with photon data ($OPENMC_XS: the directory holding cross_sections.xml). Writes $STONELAB_DATA/blanket/example and $STONELAB_DATA/blanket/example/neutpack/example_*,
# and the committed fixture packages/physics/test/neutron/fixtures/example_openmc.json.
# Wall time on 16 threads of a shared 32-core machine: see the fixture's runtime_s fields.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${STONELAB_DATA:-$ROOT/data/external}"
OUT="$DATA/blanket/example"
XS="${OPENMC_XS:?set OPENMC_XS to the directory holding cross_sections.xml}"
IMAGE="${OPENMC_IMAGE:-openmc/openmc:latest}"
read -r -a PY <<< "${OPENMC_PYTHON-python3}"
THREADS="${OMP_NUM_THREADS:-16}"
FIX="$ROOT/packages/physics/test/neutron/fixtures"
mkdir -p "$OUT/neutpack" "$FIX"
steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=(params ce fill photon mg export points summary)

omc() {
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS="$THREADS" \
    -e OPENMC_CROSS_SECTIONS=/xs/cross_sections.xml -v "$XS":/xs:ro \
    -v "$ROOT/validation/neutron_example":/code:ro -v "$DATA":/data -v "$FIX":/fix \
    "$IMAGE" "${PY[@]}" /code/run.py "$@" --params /data/blanket/example/params.json --out /data/blanket/example
}

for s in "${steps[@]}"; do
  echo "== $s ($(date -Is))"
  case "$s" in
    params) (cd "$ROOT/packages/physics" && npx vite-node scripts/neutron/example-params.ts -- "$OUT/params.json") ;;
    export) omc export --packs /data/blanket/example/neutpack ;;
    summary) omc summary --fixture /fix/example_openmc.json ;;
    *) omc "$s" ;;
  esac
done
