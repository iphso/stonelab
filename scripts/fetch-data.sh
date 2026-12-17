#!/usr/bin/env bash
# Download the public third-party datasets that some tests and scripts use into
# $STONELAB_DATA (default data/external). Each file is pinned to a commit and
# checked by sha256. Tests that need a missing dataset skip.
#
#   tcvx21/   TCV-X21 reference scenario, shot 65402 (CC BY 4.0)
#             https://github.com/SPCData/TCV-X21
#   hermes-3/ Hermes-3's independent copy of AMJUEL H.4 2.1.5 (GPL-3.0; read by a test,
#             not redistributed) https://github.com/bendudson/hermes-3
#   ercoftac/case025/  Round impinging jet, Baughn et al. 1992 / Cooper et al. 1993 (ERCOFTAC
#             Classic Collection case 025; cite the papers), for validation/coldplate/impinging_jet
#
# Not downloadable: the neutron multigroup packs (neutpack/) and activation runs come from
# an OpenMC pipeline and are generated locally (the example blanket's: validation/neutron_example/run.sh);
# their tests skip without them.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${STONELAB_DATA:-data/external}"

TCV=https://raw.githubusercontent.com/SPCData/TCV-X21/9a0a5eb13e2f0ff34494c31a66a3d32b042ddd7d/1.experimental_data/reference_scenario
H3=https://raw.githubusercontent.com/bendudson/hermes-3/8def7f949dd429139c4fac4ba0343c7823f60ec9/json_database

fetch() { # dest url sha256
  local dest="$DATA/$1"
  if [ -f "$dest" ] && echo "$3  $dest" | sha256sum -c --status; then echo "ok    $1"; return; fi
  mkdir -p "$(dirname "$dest")"
  curl -fsSL "$2" -o "$dest.part"
  echo "$3  $dest.part" | sha256sum -c --status || { echo "checksum mismatch: $1" >&2; rm -f "$dest.part"; exit 1; }
  mv "$dest.part" "$dest"; echo "got   $1"
}

# a zip, checked by sha256, then unpacked into dest/
fetch_zip() { # dest url sha256
  local dest="$DATA/$1"
  if [ -f "$dest/.sha256" ] && [ "$(cat "$dest/.sha256")" = "$3" ]; then echo "ok    $1"; return; fi
  mkdir -p "$dest"
  curl -fsSL "$2" -o "$dest.zip.part"
  echo "$3  $dest.zip.part" | sha256sum -c --status || { echo "checksum mismatch: $1" >&2; rm -f "$dest.zip.part"; exit 1; }
  python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$dest.zip.part" "$dest"
  rm -f "$dest.zip.part"; echo "$3" > "$dest/.sha256"; echo "got   $1"
}

fetch tcvx21/65402_t1.eqdsk "$TCV/65402_t1.eqdsk" c6e2bfdff4d33937ef2e617bd2e883161eb12d8ee1d059409c5dbafd5560035e
fetch tcvx21/divertor_polygon.json "$TCV/divertor_polygon.json" dce2e9e4a6243a86ee8b7ddc70fb0c065273006ee4f0ac2a2eeb5331da11a037
fetch hermes-3/json_database/AMJUEL_H.4_2.1.5.json "$H3/AMJUEL_H.4_2.1.5.json" b9f2314a7d3d362fbd1d64a83c2ff00eb6acb20397440d0700d76a1acb37c292
fetch_zip ercoftac/case025 "http://cfd.mace.manchester.ac.uk/ercoftac/lib/exe/fetch.php?media=cdata:case025:ij-allfiles.zip" 6d324a86d68123a275d0c2d826c6a922ef4ca2f03beeeb7a80e3dfa3c27ff0d8
