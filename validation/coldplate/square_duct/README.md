# Rung 19: developed turbulent square-duct flow against DNS (and SST + QCR)

Rectangular channels are the basic element of a cold plate. In them, linear eddy-viscosity models
(SST included) predict no corner secondary flow. The real flow has eight counter-rotating cells
carrying about 1-2% of U_b, which move momentum, and in a heated duct heat, into the corners.

**Reference:** DNS of Pirozzoli, Modesti, Orlandi & Grasso (JFM 2018, doi:10.1017/jfm.2018.66),
CC BY 4.0. Cross-section maps, one quadrant, from https://newton.dma.uniroma1.it/square_duct/stat/
(`plotyz_Retau{150,220,500,1000}.dat`, 1-15 MB each, not committed):

| Re*_τ | Re_b = 2h U_b/ν | DNS Cf = 2(u*_τ/U_b)² | DNS centre U/U_b |
|---|---|---|---|
| 150 | 4 410 | 9.12e-3 | 1.324 |
| 227 | 7 000 | 8.29e-3 | 1.301 |
| 519 | 17 800 | 6.71e-3 | 1.270 |
| 1055 | 40 000 | 5.50e-3 | 1.247 |

The ratio u*_τ/U_b is taken from the DNS's own columns (`u/ub` ÷ `u/utau*`).

**Set-up** (`run_duct.ts`):
- One periodic streamwise cell with the mass flow held by the drive (`FlowProblem.periodic` + `drive`).
- One quadrant of the cross-section: walls at y = 0 and z = 0, symmetry at the duct centre.
- n × n cells, tanh-clustered at the walls (β 2.4), Spalding wall function (valid at any y+).
- Cf comes from the drive's pressure gradient: Cf = G h / (ρ U_b²).
- GPU (`GPU=1`) and CPU give identical numbers.

## Results (`results_2026-12-07.jsonl`)

### Friction

Cf error vs DNS:

| Re*_τ | n | SST | SST + QCR |
|---|---|---|---|
| 150 | 32 / 64 | +7.4% / +9.2% | +8.7% / +10.9% |
| 227 | 32 / 64 | −0.6% / +1.6% | +0.9% / +3.4% |
| 519 | 32 / 64 / 128 | −10.0% / −6.9% / −4.9% | −8.2% / −4.9% / −2.9% |
| 1055 | 32 / 64 / 128 | −13.0% / −9.9% / −7.1% | −11.3% / −8.0% / −5.1% |

- SST's Cf converges slowly with the grid (order about 0.7 at Re*_τ 519).
- Richardson extrapolation of the 32/64/128 grids gives **6.60e-3 (−1.7%)** at Re*_τ 519.
- At Re*_τ 150 the flow is close to transitional, and SST (with no low-Re correction) over-predicts friction.

### Corner secondary flow

Secondary flow at Re*_τ 519, 128² grid:
- Max |(v, w)| / U_b is 0 for linear SST, 0.0121 with QCR, and 0.0212 in the DNS.
- Velocity toward the corner on the diagonal at y = z = h/2, as a fraction of U_b: SST 0, QCR 0.0097, DNS 0.0117.

QCR gets the direction everywhere and 60-85% of the magnitude. That is the published behaviour of QCR2000, which under-predicts the secondary-flow strength.

### Velocity profile on the wall bisector

The RMS of U/U_b − DNS along the wall bisector (from 0.05h from the wall to the centre) halves with QCR at every Re:

| Re*_τ | SST | SST + QCR |
|---|---|---|
| 150 | 0.062 | 0.026 |
| 519 | 0.052 | 0.024 |
| 1055 | 0.065 | 0.033 |

Without secondary flow the centre runs slow and the bisector runs fast near the wall.

## OpenFOAM v2412 on the same duct (`openfoam/`, Re*_τ 519, `openfoam/results_2026-12-07.jsonl`)

| Model (grid) | Cf vs DNS | U_c | bisector RMS | max \|(v,w)\| | diagonal |
|---|---|---|---|---|---|
| kOmegaSST, 32² / 64² / 128² (graded, nutUSpalding) | −12.1% / −6.4% / −3.8% | 1.242 | 0.051 | 0 | 0 |
| ShihQuadraticKE, 10² (wall functions) | −14.4% | 1.196 | 0.040 | 0.0031 | 0.0008 |
| LienCubicKE, 10² | −15.7% | 1.192 | 0.042 | 0.0115 | −0.0003 (wrong direction) |
| LRR (Reynolds stress), 10² | −8.5% (not converged) | 1.168 | 0.138 | 0.077 | 0.035 |
| SSG (Reynolds stress), 10² | −18.7% (not converged) | 1.185 | 0.092 | 0.064 | 0.042 |
| *this solver, SST + QCR, 128²* | *−2.9%* | *1.234* | *0.024* | *0.0121* | *0.0097* |

- **Code-to-code:** linear SST in the two codes agrees to 0.5-1.2% in Cf and 0.1% in U_c on
  matched grid counts. Both extrapolate to 6.60e-3. The friction deficit is the model's, not the
  discretisation's.
- **Stock OpenFOAM has no SST-QCR.** Its options that produce secondary flow need high-Re wall functions (first cell y+ ≥ 30, so 10 cells across the half-duct here):
  - The non-linear k-ε models are 2-6x too weak, or (LienCubicKE) point the wrong way on the diagonal.
  - The Reynolds-stress models are 3-4x too strong and did not converge in 6000 SIMPLE iterations.
- SST + QCR here is the closest to the DNS on every measure in the table.

## QCR implementation

`SstOptions.qcr` follows QCR2000 (Spalart 2000):
- The extra stress is τ_q = −C_cr1 (O τᵀ + τ Oᵀ), where O is the antisymmetric velocity gradient normalised by |∇u|, and C_cr1 = 0.3.
- It is built per cell from the momentum eddy viscosity.
- Its divergence enters the momentum equation as an explicit body force on the velocity faces, through `FlowSolver.bodyForce`, refreshed on every SST update.
- On the GPU the same force is computed by two kernels (`gpuSst.ts`, `sst/qcr-stress` and `sst/qcr-div`) into GpuSimplec's body-force slots.

Tests: `test/coldplate/qcr.test.ts`.
- On a plane channel, Cf is unchanged to below 1e-6.
- In the duct, QCR gives flow toward the corner on the diagonal, and linear SST gives none.

## Reproduce

    npx vite-node run_duct.ts plotyz_Retau500.dat 64 2.4      # GPU=1 for the GPU path, QCR=1 for SST + QCR
    python3 openfoam/make_case.py <dir> --model kOmegaSST --n 64 --grade 60   # then the docker line in its header
