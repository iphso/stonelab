#!/usr/bin/env bash
# Cold-plate validation baseline: the unit/GPU test suites, then every validation runner on its
# reference grid, sequentially on one GPU. Logs go to baseline/<date>/ (index.txt has exit codes
# and wall times); the recorded numbers live in BASELINE.md. Usage: bash baseline.sh [outdir]   (~2 h)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/baseline/$(date +%F)}"
mkdir -p "$out"
phys="$here/../../packages/physics"
run() { # name, dir, command...
  local name=$1 dir=$2; shift 2
  echo "== $name: $*" | tee -a "$out/index.txt"
  local t0=$SECONDS
  (cd "$dir" && env "$@") > "$out/$name.log" 2>&1
  echo "   exit $? in $((SECONDS - t0)) s" | tee -a "$out/index.txt"
}
git -C "$here" rev-parse --short HEAD > "$out/commit.txt"
git -C "$here" status --short -- "$here/../../packages" >> "$out/commit.txt"

run tsc            "$phys" npx tsc --noEmit -p .
run tests_cpu      "$phys" npx vitest run test/stencil test/coldplate
run tests_gpu      "$phys" npx vitest run --config vitest.coldplate.gpu.config.ts
# Rung 8: backward-facing step (Gartling 1990), three grids for Richardson extrapolation.
for g in "120 20" "240 40" "480 80"; do run "bfs_${g/ /x}" "$here/bfs_gartling" npx vite-node run_bfs.ts $g; done
# Rung 12: Qu et al. 2006 adiabatic microchannel, the two flow rates where the steady solve converges.
for re in 196 1021; do run "q06_re$re" "$here/qu_2006" npx vite-node run_q06.ts $re 25 1; done
# Rung 13: Qu & Mudawar 2002 heated heat sink, all six Fig. 7 cases.
run qm2002         "$here/qu_mudawar_2002" npx vite-node run_qm.ts 1 2
# Rung 14: Boutin 2016 laminar, 0.18 L/min, 6 mm pitch, scale 2.
run boutin_0.18    "$here/boutin_2016" npx vite-node run_boutin.ts 0.18 6 2
# Rung 15: Boutin 2016 turbulent, 1.8 L/min, SST + URANS average.
for s in 1 1.5; do run "boutin_1.8_s$s" "$here/boutin_2016" URANS_AVG=150 npx vite-node run_boutin_turb.ts sst $s 2e-4; done
# SST channel, Re 20 000: resolved wall grid and three wall-function grids.
run chan_ny60      "$here/sst_channel" ITERS=2500 npx vite-node run_channel.ts 20000 60 1.08 240 400
for ny in 12 6 4; do run "chan_ny$ny" "$here/sst_channel" ITERS=2500 npx vite-node run_channel.ts 20000 $ny 1.0 240 300; done
# Rung 16: turbulent backward-facing step (Driver & Seegmiller, NASA TMR), SST, scale 1 (~10 min).
run bfs_driver_s1 "$here/bfs_driver" DT=0.05 EVERY=5 npx vite-node run_bfs_turb.ts 1
# SST heat transfer, water (Pr 6): heated channel Nu against Gnielinski, wall-function and resolved grids.
for re in 5000 20000 50000; do for g in "6 0" "12 0" "100 1.05"; do run "heated_re${re}_ny${g% *}" "$here/sst_channel" npx vite-node run_heated.ts $re 6 $g; done; done
# Demonstration plate (no reference data): laminar Z/U/I at 0.3 and 1 L/min, SST U at 0.3 and 1 L/min.
for q in 0.3 1; do run "plate_lam_$q" "$here/plate_demo" npx vite-node run_plate.ts Z,U,I $q; done
run plate_sst_U0.3 "$here/plate_demo" TURB=1 SSTDT=2e-3 npx vite-node run_plate.ts U 0.3
run plate_sst_U1   "$here/plate_demo" TURB=1 SSTDT=1e-3 SSTAVG=100 npx vite-node run_plate.ts U 1
# Geometry import: the demo U plate from STL (20 mm stubs: SIMPLEC stalls, time-stepping fallback), and
# the round pipe (fRe, Nu_T) with stair-stepped walls, cut-cell wall distances and cut-cell apertures.
run import_plate   "$here/geometry_import" npx vite-node run_import.ts plate 0.3 0.5
run pipe_cut       "$here/geometry_import" MODES=stair,walls,apert npx vite-node run_pipe.ts 8,16,32
# Pins in cross flow: creeping flow through a square pin array against Sangani & Acrivos (~25 min).
run pins_cut       "$here/geometry_import" npx vite-node run_pins.ts 0.05,0.1,0.2 16,32,64
# Laminar cylinder drag (Re 40, the three wall modes) and the turbulent pin-fin array (Ames, Re_D 10 000,
# cut-cell apertures).
run cylinder_cut   "$here/geometry_import" MODES=stair,walls,apert npx vite-node run_cylinder.ts 40 16,32
run pinfin_ames_s1 "$here/pinfin_ames" CUT=ap OUT=/dev/null npx vite-node run_pinfin.ts 10000 1
echo "done" | tee -a "$out/index.txt"
