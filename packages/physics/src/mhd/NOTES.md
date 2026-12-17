# MHD duct flow for liquid-metal / molten-salt blankets (`src/mhd`)

Fully developed, laminar, inertialess MHD flow in rectangular ducts with thin conducting
walls in a uniform transverse field. It also covers MHD-modified laminar heat transfer, the
SM82 quasi-2-D model, and properties for Pb-17Li, Li, FLiBe and FLiNaK. The code is
TypeScript, runs in the browser, and needs no GPU.

Regenerate the numbers with `npx vite-node test/mhd/validate.ts`, run from
`packages/physics`; it writes `validation.json`. The tests live in `test/mhd/mhd.test.ts`.

## Conventions (all modules)

- Lengths are scaled by **a, the half-width along B**. The Hartmann walls are at y = ±1 and
  the side walls at x = ±λ, with λ = b/a.
- Ha = B a √(σ/μ). The scalings are u\* = u μ/(G a²) with G = −dp/dz, and k_p = G/(σ U B²) = 1/(Ha² ū\*).
- The wall conductance ratio is c = σ_w t_w/(σ a) for **every** wall. Side walls are also
  referred to a, not to b.
- The thin-wall condition (Walker 1981) is c ∂b/∂n + b = 0. c = 0 means insulating and
  c = ∞ means perfectly conducting.
- Smolentsev et al. 2015 call our a "b". Their Q equals 4λū\*.

## Methods

- **`duct.ts` (2-D solver).**
  - It solves ∇²u + Ha ∂b/∂y = −1 and ∇²b + Ha ∂u/∂y = 0 for the axial velocity u and the
    induced field b, with vertex-centred finite volumes on a tensor grid.
  - The grid uses tanh stretching. The first cell is (1/Ha)/8 at the Hartmann walls and
    Ha^-1/2/20 at the side walls.
  - The thin-wall condition enters as a Robin flux on the boundary half-cells. The Ha terms
    are central (face averages).
  - Each wall can have its own c. When both Hartmann walls match, or both side walls match,
    the solver uses the symmetry and solves only half or a quarter of the section.
  - It does one sparse direct solve with the EHD tier's `GridSolver` (nested-dissection
    multifrontal LU). It runs on wasm-compute-kit's `Multifrontal` when the host has called
    `setFrontalEngine`, and on the TS frontal path otherwise.
  - The default grid is 64 × 64 cells per quarter. An axis without symmetry gets 2 × 48 cells.
- **`analytic.ts` (series solutions).**
  - The series uses a Fourier expansion across the field, with an exact two-exponential
    solution along B for each mode. Each exponential is written to decay from its own wall,
    so the series is stable at any Ha.
  - It covers insulating side walls with any Hartmann-wall conductance: Shercliff 1953 for
    c_H = 0, and Hunt 1965 for c_H > 0, including c_H = ∞.
  - It takes about 5 ms per case.
  - The file also has the exact 1-D Hartmann flow for wall conductance c, the Poiseuille
    rectangle, and the high-Ha asymptotes.
- **`heat.ts` (fully developed heat transfer).**
  - It solves ∇²θ = (u/ū) S − s(x,y) on the duct grid with the MHD velocity, so the MHD
    effect enters only through u: the flat core, the Hartmann layers and the side jets.
  - Mode H1: the walls are isothermal around the perimeter, and the output is Nu.
  - Mode flux: each wall has a prescribed flux, optionally with volumetric heating. The output
    is the wall-minus-bulk temperature and the hot spot.
  - There is no buoyancy and no turbulence.
- **`q2d.ts` (SM82 quasi-2-D model).**
  - The Hartmann braking is τ_H⁻¹ = ν K_H / a², where K_H comes from the exact 1-D Hartmann
    flow with wall conductance c_H.
  - Provided are the fully developed across-channel velocity (closed form) and a
    depth-averaged energy equation.
  - It assumes no-slip, insulating side walls. It has no time-dependent or turbulent Q2D
    solver.
- **`channel.ts` (dimensional front end).**
  - Inputs: fluid, T, B, a, b, walls (thickness and σ_w, or c directly), and U or Q.
  - Outputs: Ha, Re, N, c, k_p, dp/dz, Δp, pumping power, the velocity field, layer
    thicknesses, and optionally the heat results.
  - It warns when N < 10, Re/Ha > 200, Ha > 1e5, T is outside a correlation's range, or the
    wall is thick.

## Results (`validation.json`)

| Check | Result |
|---|---|
| 2-D solver vs Shercliff/Hunt series: 99 cases, λ = 0.5/1/4, c_H = 0, 0.01, 0.1, 1, ∞, Ha = 10 to 1e5 | worst k_p error **0.20 %** (Hunt, c_H = ∞, Ha = 1e5); worst profile error **0.30 % of u_max** (on both centrelines, through the jets) |
| Same, at Ha ≤ 1.5e4 | k_p ≤ 0.13 %, profile ≤ 0.25 % |
| Ha = 0 (Poiseuille, square) | −0.016 % |
| Smolentsev 2015 Table I: A1 Shercliff and A2 Hunt with c_H = 0.01, Ha = 500 to 15000 | all 8 within **0.035 %** of the published analytical Q. Our series reproduces their analytical values to ≤ 0.025 %. Their own code's values sit 0.3 to 0.9 % below theirs for A2 |
| Grid convergence (32/64/128 cells, conducting side walls, Ha = 1e3 and 1e4) | observed order 1.8 to 2.3; default grid within 0.035 % of the Richardson value (Hunt c_H = ∞ at Ha = 1e4: −0.11 % vs exact) |
| Quarter-domain vs full-domain solve | agree to 1e-13 |
| Thin-wall asymptote c/(1+c+1/(3λ)), Ha = 1e4 | within 0.1 to 0.7 % for c ≥ 0.5; **16 to 28 % low at c = 0.01** (needs Ha ≫ c⁻⁴) |
| Priede/Walker form with the side-layer term α Ha^-1/2 | within 1.4 % for all walls equal; Hunt-type within 1.2 % at Ha ≥ 1e4 (10 % at c_H = 0.01, Ha = 1e3) |
| Shercliff asymptote 1/Ha (1 + 1/Ha + 0.851/(λ√Ha)) | 0.08 % at Ha = 1e3; ≤ 7e-5 at Ha ≥ 1e4 |
| Heat, Ha = 0: Nu_H1 for aspect ratios 1, 2, 4, 8 vs Shah & London (3.608, 4.123, 5.331, 6.490) | ≤ 0.023 % |
| Heat, Ha = 0: square Nu_H2 vs 3.091 | −0.14 % |
| Heat, insulating duct at high Ha | approaches the slug-flow limit 7.1135 from below (7.000 at Ha = 1e4). Hunt c_H = 0.1 gives Nu_H1 = 55.9 at Ha = 1e4 (wall jets) |
| Q2D vs series, insulating walls | 1.6 % (Ha = 100) to 0.15 % (Ha = 1e4) at λ = 1; ≤ 0.4 % at λ = 4 |
| Q2D vs series, conducting Hartmann walls with insulating side walls | **fails**: +9 % to +270 %, because SM82 has no Hunt jets |
| Q2D vs 2-D, depth-averaged heat with side-wall heating | ≤ 0.16 % |
| Timing (Node, TS frontal path; median) | symmetric quarter (8.5k unknowns) about 70 to 100 ms; fully asymmetric about 0.2 to 0.35 s; heat 0.1 to 0.15 s. With the wasm Multifrontal, about 3.5× faster (24 ms quarter / 112 ms full at 48 cells) |

ARC-class check (10 T, 10 cm square duct, 3 mm wall at 1e6 S/m, U = 0.1 m/s):

| Fluid | T | Ha | c | k_p | dp/dz |
|---|---|---|---|---|---|
| PbLi | 723 K | 1.27e4 | 0.072 | 0.053 | 440 kPa/m |
| Li | 723 K | 4.6e4 | 0.020 | 0.0157 | 468 kPa/m |
| FLiBe | 873 K | 80 | 272 | 1.01 | 2.2 kPa/m (N = 5.5, inertia not negligible) |

## Materials (`materials.ts`; the source is cited per property in the code)

- **Pb-17Li**
  - Recommendations from Martelli et al. 2019, Table 1 (FED 138:183, read in the EUROfusion
    preprint):
    - ρ from Stankus.
    - cp and μ from Schulz. μ is fitted for 508 to 625 K and extrapolated above that.
    - k from Mogahed: 9.148 + 0.019631 T. Authors scatter by ±38 %.
    - σ from Hubberstey 1991 (17 at.%, 600 to 800 K). It is about 10 % higher than Schulz.
  - Schulz σ, which Mas de les Valls 2008 also quotes, is available as `PBLI_SIGMA_SCHULZ`.
  - Mas de les Valls 2008 itself was not read (paywalled). Its often-quoted k = 1.95 + 0.0195 T
    is about 30 % below Mogahed and is **not** used.
- **Li**
  - ρ: Jeppson HEDL-TME-78-15.
  - μ, k, cp: Ohse 1985 via Zinkle 1998.
  - σ: Davison 1968, eq. 2. It matches NIST (Chi 1979) to about 2 %. The Ohse resistivity
    polynomial as printed in Zinkle diverges above 900 K, so it is not used.
- **FLiBe**
  - ρ: Janz 1974.
  - μ, k = 1.0, cp: Cantor ORNL-TM-2316.
  - σ: Janz 1974, Table 49b, fitted for about 750 to 920 K and extrapolated outside that.
  - The Romatoski & Hu 2017 paper itself was **not read** (download blocked). Its ρ, μ and cp
    agree with these values; it recommends k ≈ 1.1.
- **FLiNaK**
  - ρ, μ, k, cp: Sohal 2010 (INL/EXT-10-18297), eqs. 2.3, 2.7, 2.10 and 2.9.
  - **There is no sourced electrical conductivity.** `sigma` is null, and `evaluateChannel`
    throws unless you pass `sigma`. The ARC-table row in `validation.json` assumes 200 S/m and
    is labelled as such.
- `WALL_SIGMA_APPROX` (steel 1e6 S/m, SiC FCI 100 S/m) holds unsourced order-of-magnitude
  values.

## Caveats and what is NOT validated

- **Conducting side walls (c_S > 0).** These are verified only by grid convergence,
  quarter-vs-full agreement, and the high-Ha thin-wall asymptotes. No exact solution was
  compared, because the series needs insulating side walls.
- **Asymmetric walls.** These are checked only for consistency: the full solve matches the
  quarter solve when the walls happen to be symmetric.
- **MHD heat transfer.** There is no external MHD Nu benchmark. Only the Ha = 0 limits and
  the slug limit are checked.
- **Smolentsev 2015 problems B to E.** These are not reproduced: the ALEX 3-D fringing field,
  Q2D turbulence, 3-D turbulence and buoyant convection need 3-D, transient or turbulent
  solvers, and their reference data are published as figures only.
- **Physics left out:** inertia, 3-D effects (manifolds, bends, field gradients, entrance
  length), turbulence and Hartmann-layer transition, buoyancy and MHD mixed convection, and
  flow-channel-insert gaps. The model assumes thin walls (t_w ≪ a) and constant properties
  over the section.
- **Pb-17Li.** The k scatter of ±38 % dominates any thermal answer. μ above 625 K is an
  extrapolation.

## Sources

- Shercliff 1953, Proc. Camb. Phil. Soc. 49:136.
- Hunt 1965, JFM 21:577.
- Walker 1981, J. Méc. 20:79.
- Priede, Arlt & Bühler 2016, JFM (arXiv:1510.09222), App. A.
- Smolentsev et al. 2015, FED 100:65, Table I.
- Sommeria & Moreau 1982, JFM 118:507.
- Shah & London 1978, *Laminar Flow Forced Convection in Ducts* (also Incropera, Table 8.1).
- Martelli et al. 2019, FED 138:183.
- Favuzza 2024, Results in Materials 23:100622.
- Davison 1968, NASA TN D-4650.
- Zinkle 1998, "Summary of physical properties for lithium, Pb-17Li, and (LiF)n·BeF2 coolants".
- Jeppson et al. 1978, HEDL-TME-78-15.
- Chi 1979, JPCRD 8:339.
- Janz 1974, JPCRD 3:1.
- Cantor 1968, ORNL-TM-2316.
- Sohal et al. 2010, INL/EXT-10-18297.
