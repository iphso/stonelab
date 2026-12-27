# Rung 22: turbulent flow through a 180° square U-bend (ERCOFTAC case 006)

A serpentine cold plate turns its coolant through a hairpin at the end of every pass. This rung tests that
turn at Re 56 690, where the secondary (Dean) flow is strongest and the cut-cell treatment of curved walls
carries the whole bend.

**Data.** ERCOFTAC Classic Collection case 006 (CC BY-NC-SA 4.0, so the files are
not part of the Apache-licensed release: download case 006 from cfd.mace.manchester.ac.uk into `data/`). Choi, Moon & Yang (1990), rotatable hot wire; the bend of Chang, Humphrey &
Modavi (1983, PhysicoChem. Hydrodyn. 4:243).
- **Geometry:** D = 88.9 mm square, centreline radius 3.357 D; about 30 D of straight duct before the bend.
- **Flow:** air, W_B = 11 m/s, Re = 56 690, fully developed at the bend inlet.
- **Measurements:** W, V, U (streamwise, radial, spanwise) on 4 × 14 points over the half section at
  Ψ = 0, 45, 90, 135, 180°. Coordinates: x/D from a side wall (0) to the symmetry plane (0.5), y/D from the
  inner wall (0) to the outer wall (1). Reynolds stresses in `sqd-rss-*.dat` (not compared yet).
- **Pressure / uncertainty:** none. "Analysed but no published values."
- **Inlet:** a developed duct profile (`inlet-data.dat`: U V W k ε over the half section), applied here 3 D
  upstream of the bend.

**Set-up** (`run_ubend.ts`, GPU SIMPLEC + SST, k-based wall function, linear upwind). Half the span
(symmetry plane at z = 0). Straight duct walls on grid faces; the bend's two curved walls cut the cells
(`cutCellApertures`). Inlet: the measured W profile scaled to W_B, turbulence intensity 7.0% from its mean
k, length 0.07 D. Outlet duct 3 D long, static pressure. Loss K between 1 D up- and downstream.

**OpenFOAM v2412 reference** (`openfoam/`): the same domain, mapped inlet profile and k/ω on a body-fitted
blockMesh (arc edges, same cross-section spacing), simpleFoam, kOmegaSST, nutkWallFunction, linearUpwind,
8 ranks. Residuals ~1e-6 at 6000 iterations.

## Results

RMS against the 280 measured points (units of W_B), the static-pressure loss K between 1 D up- and
downstream, and the total-pressure loss through the same two planes, flux-weighted (`ENERGY=1`,
`openfoam/energy.py`; the K that does not depend on how uneven the profile 1 D downstream still is):

| Cells across D | Ours: W | Ours: V, U | Ours: K | Ours: flux loss | OpenFOAM: W | OpenFOAM: V, U | OpenFOAM: K | OpenFOAM: flux loss |
|---|---|---|---|---|---|---|---|---|
| 20 | **0.088** | **0.045** | 0.450 | 0.401 | 0.096 | 0.048 | 0.379 | 0.315 |
| 40 | 0.085 | **0.046** | 0.437 | 0.384 | **0.072** | 0.047 | 0.336 | 0.318 |
| 20, before 2026-12-16 | 0.088 | 0.044 | 0.525 | 0.467 | | | | |
| 40, before 2026-12-16 | 0.090 | 0.045 | 0.478 | | | | | |

(2026-12-16 logs: `run_2026-12-16_n*.log`; OpenFOAM `openfoam/results_2026-12-16.txt`, inlet as exact face
values.) OpenFOAM's flux loss is grid-converged (0.315, 0.318); its static K falls with the grid only
because the profile 1 D after the turn changes. No loss was measured, so velocities are the only data.

## Physics consistency check (2026-12-16)

The turbulent loss gap was taken apart in five steps, each in both codes on the same domain and inflow.

1. **Laminar, Re 500, exact inflow** (`RE=500 INLET=lam NOSST=1`; `openfoam/make_case.py --re 500 --laminar
   --inlet lam`). With no turbulence model the codes agree to grid convergence: K 2.719 / 2.536 / 2.511 at
   20 / 40 / 60 cells against OpenFOAM's 2.572 / 2.518 / 2.507 (0.2% apart at 60), and the velocities at
   the 280 points differ by 0.011 W_B RMS at 40 cells (`openfoam/cmp.py`), a third of OpenFOAM's own
   change from 20 to 40 cells (0.033). The cut-cell walls, curvature and secondary flow are right.
   - On the way: OpenFOAM's `timeVaryingMappedFixedValue` (planarInterpolation) carried 3% too little flow
     with the laminar profile (and 0.4-1% too much with the data table). `openfoam/inlet_fix.py` now writes
     the inlet as face values of the same function this solver applies.
2. **Energy budget** (`ENERGY=1`, `openfoam/energy.py`): the total-pressure flux lost between the planes
   against the wall-shear work, the viscous dissipation, and the rest. Ours is exact for the discrete
   operators (its residual work closes to 1e-4); OpenFOAM's is a face sum (its rest 2% / 0.5% laminar).
   Turbulent, 20 cells, before the fix: flux 0.467 = wall 0.256 + viscous 0.113 + **convection 0.097**;
   OpenFOAM 0.315 = wall 0.228 + viscous 0.135 - 0.047. The excess was numerical, not physical.
3. **Not the eddy viscosity**: OpenFOAM's ν_t frozen into this solver (`FROZEN=`, `openfoam/nut_dump.py`)
   left K at 0.519. Not the wall shear: per wall (`WALLTAU=1`, `openfoam/walls.py`) ours was *lower* than
   OpenFOAM's on the outer wall through the turn.
4. **An inviscid bend** (`RE=1000000 INLET=uniform NOSST=1`) isolates it: with nothing to dissipate,
   linear upwind lost 0.099 of a velocity head at 20 cells and 0.082 at 40 (unconverged), where a
   body-fitted mesh loses ~0. The cause: momentum convection read a face closed by a cut wall as the
   wall's 0. Fluid sliding past each stair of the cut wall carried zero streamwise momentum across the
   CV faces beside the closed face and the pressure had to put it back -- a loss per stair that does not
   fall with the grid, and large only where the near-wall velocity is (wall functions; not a resolved
   laminar layer, hence step 1's agreement). Dropping thin cut cells (`MINFRAC` 0.3, 0.5: K 0.79, 0.94)
   made it worse, as more stairs would.
5. **The fix** (`FlowSolver.closedFaceConvection`, CPU and GPU): convection reads a closed face as its
   open neighbours -- along the component's axis when seen from across, across when seen along -- so
   the CVs on the two sides of a stair trade the same value; diffusion keeps the no-slip 0. Inviscid loss
   0.099 -> 0.014 (20 cells); the turbulent convection term 0.097 -> 0.013; laminar results unchanged
   (K 2.722, 2.537; 0.0112 RMS to OpenFOAM); off cut cells the arithmetic is bit-for-bit the old.

**What is left, and where it stands.** The flux loss is still 27% above OpenFOAM's at 20 cells (0.401 vs
0.315) and 21% at 40 (0.384 vs 0.318, where this solver's convection term is now -0.004), now mostly
wall-shear work (0.285 vs 0.228 at 20 cells), and through the turn this solver's ν_t falls
25-35% below OpenFOAM's (centreline bins at 40 cells: 85 vs 117 ν at s = 5 D, 63 vs 95 at 9 D;
`bins_2026-12-16_n40.txt`, `openfoam/bins_2026-12-16_n40.txt`). The 90° bend (rung 21), which has measured wall pressures, shows the same: with
OpenFOAM's ν_t frozen in, its spurious low-speed region on the inner wall after the turn goes away (exit
station 0.133 -> 0.069 V_b RMS). So the next item is the SST near curved cut walls, not the momentum
discretisation. Tried and reverted: pinning the wall cell's ω at no less than half a cell from the wall
(the sublayer ω at a thin cut cell's own distance is up to 600x a full cell's) -- rung 21 got worse
(Cp RMS 0.117). Also measured: the momentum equation applies 0.83-0.87 of the wall-function shear on the
curved walls (the projected-area partial-face shear); a 45° turbulent channel (`bend90/tilted_channel.ts
<h> 45 40000`, WF=k) reads 17-59% low in friction depending on where the wall cuts the cells -- open.

## Reproduce

    npx vite-node run_ubend.ts 20                      # SST, data inlet; ENERGY=1 WALLTAU=1 BINS=1 LINE=<psi> diagnostics
    RE=500 INLET=lam LUP=3 NOSST=1 npx vite-node run_ubend.ts 40
    RE=1000000 INLET=uniform LUP=3 NOSST=1 ENERGY=1 npx vite-node run_ubend.ts 20   # inviscid stair loss
    python3 openfoam/make_case.py <dir> --n 20         # then openfoam/inlet_fix.py after blockMesh (see its header)
    python3 openfoam/post.py <dir>; python3 openfoam/energy.py <dir>; python3 openfoam/cmp.py <ours.json> <dir>
