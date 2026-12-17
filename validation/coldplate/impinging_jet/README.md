# Rung 20: round impinging jet, local Nusselt number (ERCOFTAC case 025)

Jet-impingement cold plates cool hot spots with a jet onto the base plate. This rung tests the stagnation and wall-jet heat transfer that sets their performance. It also tests the two boundary conditions such a model needs:
- a free, entraining surrounding (total-pressure openings);
- a uniformly heated wall.

**Reference data.** ERCOFTAC Classic Collection case 025
(`cfd.mace.manchester.ac.uk/ercoftac/...case025:ij-allfiles.zip`; `scripts/fetch-data.sh` downloads it into `$STONELAB_DATA/ercoftac/case025`).
- **Heat transfer:** Baughn et al. (1992), local Nu / Re^0.7 to r/D 5 on a uniform-flux plate (±2.4%).
- **Flow:** Cooper et al. (1993), single-wire mean radial velocity at r/D 0.5-3 (±2%).
- **Conditions:** fully developed pipe jet, air, Re_D 23 000, nozzle-to-plate H/D 2 and 6.
- **File quirk:** `ij6lr-nuss.dat`'s header says H/D 2, Re 70 000, but its values are H/D 6, Re 23 000.

**Set-up** (`run_jet.ts`; GPU SIMPLEC + GPU SST through `solveChtGpu`):
- **Domain:** a quarter, with symmetry planes x = 0 and z = 0, radius 6D.
- **Jet:** the exit at y = H carries a 1/7-power pipe profile for r < D/2, with 4% / 0.07D inflow turbulence.
- **Openings:** the rest of the top and the far sides are total-pressure openings (`totalPressure: true`, p0 = 0). Entrained air carries 1e-3 of the jet's k (`ambientK`).
- **Plate:** y = 0, uniform flux, wall-resolved (first-cell y+ ≤ 1.2).
- **Grids:** 96 radial cells (a quarter of them across the jet) by 96 (H/D 2) or 144 (H/D 6) wall-normal cells: 0.88M and 1.33M cells.
- **Nu:** from the plate temperature (first cell + q y₁ / k).
- **Run times:** 13 min (H/D 2) and 28 min (H/D 6) on the shared GPU.

**OpenFOAM v2412 reference** (`openfoam/`):
- An axisymmetric 5° wedge, kOmegaSST, simpleFoam, with the same inflow, openings and turbulence.
- Temperature is a passive scalar (scalarTransport, Pr_t 0.85).
- Two grids at H/D 2 (60² and 160 × 120 cells); the result changes by < 3% between them.

## Results (`run_2026-12-07_hd*_n96.log`, `openfoam/results_2026-12-07.txt`)

Nu / Re^0.7, error against Baughn et al.:

| r/D | H/D 2: ours | H/D 2: OpenFOAM | H/D 6: ours | H/D 6: OpenFOAM |
|---|---|---|---|---|
| 0 | +9.8% | +12.8% | +33.6% | +39.6% |
| ~0.9 | +21.9% | +26.2% | +35.5% | +46.1% |
| ~1.3 / 1.5 (H/D 2 minimum) | +19.2% | +25.6% | +39.8% | +52.3% |
| ~1.9-2.2 (H/D 2 secondary peak) | -1.4 / -8.9% | +6.3 / -0.8% | +22.9 / +15.0% | +35.0 / +26.7% |
| 2.8 | -8.0% | +0.5% | +1.0% | +11.7% |
| 4.7 | -4.7% | +4.2% | -8.0% | +1.1% |
| **RMS over all points** | **14.3%** | 16.1% | **21.9%** | 28.9% |

**Stagnation region.** Both SST codes over-predict stagnation-region Nu. This is the known
stagnation-point anomaly of two-equation models: too much k is produced where the flow is strained
normal to the wall. Both also miss the H/D 2 secondary peak at r/D 2.
- This solver is 3-16 points closer to the data than OpenFOAM through r/D 2.
- Along the jet axis the two codes agree to 1-10% in velocity and k (probes in the logs).
- At H/D 6 both wall jets are 30-40% too slow: SST spreads the free round jet too fast over 6D (the round-jet anomaly).
- Kato-Launder production (`KL=1`) changes the H/D 2 result by < 3%. Here the excess k comes from the jet's shear layer, not from the stagnation strain.

**Wall jet (r/D > 2.5).** The two codes bracket the data:
- This solver is 5-9% low.
- OpenFOAM, with constant Pr_t 0.85, is 0-4% high.
- The difference is Kays' Pr_t (below). With constant Pr_t 0.85 this solver gives +1 to +5%, as OpenFOAM does.

**Grid.** On the 64³ grid, the wall-jet peak velocity at r/D 1.5 is 0.80 U_b; at 96³ it is 0.865. The OpenFOAM wedge gives 0.92, and the experiment 0.96. The 3-D Cartesian quarter needs about 96 radial cells before the turning region converges. The axisymmetric wedge is converged at 60 cells.

## What this rung changed in the solver

**1. Total-pressure openings** (`FlowPatch` outlet `totalPressure`, CPU and GPU).
- With a fixed static pressure on the entraining top boundary, SIMPLEC diverged within 10 iterations.
- Fluid entering through an opening now arrives at static p0 − ρu²/2. The term is implicit (ρ|u|A/2 on the diagonal).
- Test `opening.test.ts`: a frictionless channel from an opening to a static exit reaches Bernoulli's speed exactly.
- Pressure-driven flows with no fixed inflow now have a mass scale, the Bernoulli speed of the outlets' pressure difference. Before, the residual was NaN.

**2. Ambient turbulence for entrained fluid** (`SstOptions.ambientK`): fluid entering through outlets can carry a lower k than the inlet's, as OpenFOAM's inletOutlet does. The effect here is < 1%.

**3. Thermal wall function "auto" and Kays' Pr_t** (new defaults; `sst_channel/README.md` has the table).
- The Kader-law cap, applied on this wall-resolved grid, put wall-jet Nu 16% low, because the wall jet is far from equilibrium.
- It now applies only where the wall cell does not resolve the conductive sublayer.
- Kays' local Pr_t keeps the resolved developed channel within 7% of Gnielinski at Pr 6 and Pr 0.71, as before.

## Reproduce

    npx vite-node run_jet.ts 2 23000 96 96      # H/D 2 (KL=1 Kato-Launder, TWF=1|0|auto, PRT=0.85|kays)
    npx vite-node run_jet.ts 6 23000 96 144     # H/D 6
    python3 openfoam/make_case.py <dir> --hd 2 --nj 40 --nr 120 --ny 120   # then the docker line in its header
    python3 openfoam/post.py <dir> $STONELAB_DATA/ercoftac/case025/ij2lr-nuss.dat
