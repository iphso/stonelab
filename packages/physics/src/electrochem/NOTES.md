# Molten-salt electrochemistry (`src/electrochem`)

The electrochemistry core for molten-salt electrowinning cells: rare-earth chloride/fluoride cells first, built for the `phoenix` project. Like `mhd/`, it is TypeScript that runs in the browser and needs no GPU.

Tests: `test/electrochem/current2d.test.ts` and `cell.test.ts` (24 tests in all). The thermochem checks reproduce the literature fits within 0.025 V, FactSage's Nd₂O₃/CO 1.297 V at 1323 K within 0.02 V, and the Boudouard K = 1 crossing between 940 and 990 K. Run it from `packages/physics` with `npx vitest run test/electrochem`, which takes about 45 s.

## Modules

- **`kinetics.ts`** — electrode surface kinetics on a standard-state basis.
  - Rate: `j = i0 (aR Ea − aO Ec) / (1 + i0 Ea/LR + i0 Ec/LO)`.
    - `aR`, `aO` are bulk activities.
    - `LR`, `LO` are limiting currents per unit activity.
  - `capR` / `capO` pin a surface activity at 1 once the species forms its own phase. Examples: a metal nucleating on a foreign substrate, or Cl₂ bubbles.
  - A surface is a list of reactions that share one metal potential.
  - Also here: the Nernst potential, the charge-transfer resistance, and a 1-D surface-potential inverse.
- **`current2d.ts`** — secondary current distribution in a planar cell cross-section. Currents are per unit depth.
  - The bath is ohmic.
  - Every metal body is an equipotential with a kinetic surface. Each body is driven at a set potential or a set current, or is left floating. A floating body is a bipolar conductor: a ladle, a cup, an unconnected crucible.
  - Cut faces use Shortley-Weller distances. The interface potential on each face is an unknown.
  - Reaction area per face is `h |n·e_axis|`, so the staircase never enters the area.
  - The whole system is solved by damped Newton with sparse LU (`ehd/sparse`, nested dissection).
- **`thermochem.ts`** + generated `thermo_data.ts` — reversible voltages from dfG(T) tables.
  - Sources: JANAF, and Konings & Kovács with the ΔCp correction, generated from `phoenix/data/literature.json` by `phoenix/tools/gen_thermo_ts.py`.
  - Nernst corrections for salt activity, metal activity and gas pressure.
  - Boudouard equilibrium.
- **`salts.ts`** — Janz pure-salt density, conductivity and viscosity, each flagged when extrapolated. NdCl₃ conductivity is from Potapov 2007, because Janz reads 25 % low at 1073 K.
  - Mixture conductivity: ln-linear in mole fraction × 0.88, σ_ln = 0.15.
    - The factor is calibrated on Potapov 2007 LiCl–NdCl₃: 12 compositions, residual 5 %.
    - Blind checks: LiCl–KCl–NdCl₃ within 1 %; KCl–NdCl₃ 5–23 % high.
    - The earlier 0.6 estimate was ~1.6× low.
  - Mixture viscosity is a ln-linear estimate.
- **`cell0d.ts`** — lumped cell.
  - V(I) = E_rev + η_a + η_c + I(R_bath + R_ext).
  - Current efficiency = 1 − I_loss/I, a back-reaction loss current.
  - Also here: two-rod geometric resistance (bipolar coordinates), Bruggeman voidage correction, kWh/kg.
- **`faraday.ts`** — g/Ah, occluded-salt fraction from an apparent yield, and the effective current implied by a deposit mass.
- **`heat.ts`** — heat balance.
  - Formation enthalpies by Gibbs-Helmholtz on the same dfG(T) tables (so E_rev and E_tn can't disagree); thermoneutral voltage; feed sensible heat from the generated Cp polynomials.
  - Heat-balance voltage E_hb; cell heat Q = I V − CE I E_hb; wall loss through `thermal/slab` with convection + radiation.
  - Checks: JANAF dfH(1000 K) of CO, CO2 within 0.3 kJ/mol; E_tn equals the E_dec(T) fit intercepts within 0.03 V; one-layer analytic wall.
- **`masstransfer.ts`** — free-convection Nernst layer at a vertical electrode.
  - Uses Wilke–Eisenberg–Tobias Sh = 0.66 (Gr Sc)^¼ (turbulent 0.31 (Gr Sc)^⅓ above 1e12).
  - Depletion-driven density difference, solved as a fixed point below the limiting current.
  - `coLayer` gives the layer for a second species, ∝ D^⅓.
  - Tests: the limiting-current identity and the L^⅕ j^−⅕ scaling.
- **`axisym.ts`** — (r, z) primary current distribution: bath conductance of a round cell between two equipotential electrodes.
  - Finite volumes on a uniform grid, harmonic-mean face conductivities, Jacobi-preconditioned CG. `kappaFactor` puts a local conductivity factor (gas voids, Bruggeman) into the bath.
  - Tests: coaxial cylinders 2πκL/ln(b/a) and parallel plates within 1 %; a void factor scales G exactly.
  - Against measurement (phoenix/validation/ri9391_check.ts): USBM RI 9391's 5.5 cm cell, blind bath R 0.26–0.28 Ω vs a measured dV/dI of 0.265 Ω (Mg–Zn); the Mg–Cd series reads 0.172 Ω, unexplained.
- **Gas-driven flow** lives in `src/flow` (generic): `rans.ts` takes a body `force`, a `freeSlipTop` bath surface, and `vRef`/`kInit` for closed force-driven domains; `drift.ts` transports the gas fraction (liquid velocity + bubble slip + turbulent dispersion) and couples its buoyancy back (`solveBubbly`).
  - Tests (test/flow): exact developed recirculation of a core-forced cylinder (< 2 %), still-liquid gas column, gas conservation to 1e-6.
  - `dBubble` adds Sato's bubble-induced dispersion (0.6 α d_b u_s). Without it a point source gives a grid-dependent, 3× too concentrated plume core.
  - Against measurement (phoenix/validation/iguchi_check.ts, Iguchi et al. 1991 air–water plume, blind, literature constants): centreline liquid velocity 0.95 / 1.08 / 1.20 × measured at Q = 10.3 / 20.6 / 41.4 cm³/s, grid-converged to ~8 %; axis gas fraction 1.2–1.5× high. Missing: bubble-induced turbulence in the liquid momentum (the overshoot grows with Q).
- **Back-reaction** (`src/flow/species.ts`, generic): a dissolved species on the RANS flow. Upwind convection, turbulent (ν_t/Sc_t) plus molecular plus optional extra dispersion, a first-order volumetric sink, and wall exchange k(c_w − c). `wallMassTransfer` gives the high-Sc wall coefficient from the wall cell's k (u_τ = C_μ^¼ k^½, Shaw–Hanratty K⁺ = 0.0889 Sc^−0.704).
  - Tests (test/flow/species.test.ts): plates in series with the wall coefficients, the √(DS) reaction-layer flux, and conservation in a gas-stirred cell.
  - Against measurement (phoenix/validation/backreaction_check.ts, backreaction_summary.md). Metal leaves the pool at its solubility (one scale per data set, unknown) and is destroyed at the anode (wall or Stephan–Vogt), in the bubbles (Higbie k_L·6α/d_b) and at the surface.
    - Dorreen 2000, CE vs current: blind within 1.1 points at 20–58 A, converged on the two finest grids. Coarse grids are off by up to 11 points; use h ≲ 0.6 mm for a 15 mm anode–wall gap.
    - USBM RI 7353, gap loss ratio: 1.51–2.09 vs 1.54 measured. The bracket comes from the unreported salt level.
    - Dorreen gap control: −1.4 to +3.1 vs +0.3 ± 1.4 points over 30 → 45 mm, measured inside the bracket. The bracket comes from the unreported bath level: −1.4 at fixed bath depth, +3.1 with the bath topped up. The single fixed-depth points are grid-noisy (±2); the slope holds on both fine grids.
    - Two other fixes ruled out:
      - A gap-independent transfer floor (free convection) can't fix the gap without breaking the current series: a floor big enough to flatten the gap takes 20 A from 70 % to 46 %.
      - Bubble-induced turbulence (`solveBubbly({ bit })`, Pfleger & Becker 2001, C_k = 1) slows the Iguchi plume to 0.52–0.78 of measured. The option exists but is off by default.
    - Gas trapped under a horizontal anode overhang keeps the drift Picard's max-norm residual from converging; the integrals are unaffected (< 3 %).
- **`shuttle.ts`** — divalent-ion CE loss; `strippingRecapture`: stripping coulometry also counts the escaped M²⁺ that diffuses back (80 % of it over a strip 4× the plating time), so a stripped "CE" is not a metal CE.
  - Comproportionation equilibrium at the metal (x2³/(f x3)² = exp(2FΔ/RT)), fluoride free fraction (stoichiometric toy, onset-calibrated), loss current F D c2/δ, CE.
  - Against measurement (phoenix/validation): with literature E* and D, it matches Yuan 2024 at 1073 K qualitatively. It overpredicts Holcombe 2024's 500–600 °C loss ~20×, so treat it as unvalidated below 800 °C.

## Validation

| Test | Reference | Result |
|---|---|---|
| Concentric rod cathode / crucible-wall anode, nonlinear Butler-Volmer at both | Exact: one scalar equation in I | < 2 % at h = 0.4 mm. Error falls with h; charge conserved to 1e-8; wetted perimeters within ~5 % |
| Two rods in a large insulating disc, fast kinetics | πκΔV / [arccosh(d/2a) + ln((R²+s²)/(R²−s²))] (line sources + Neumann images) | within 3 % |
| Absent product (Fe → Fe²⁺, no Fe²⁺ in the bath) | Rate → LO·exp(n f ε), the Nernst-limited rate | 4 digits |
| Floating Fe ladle (1.8 V reaction gap) | Qualitative: off below threshold, on above it between the electrodes, shielded behind the cathode | Passes. Ladle net current < 1e-6 of the cell current |

## Things learned building it (each was a failing test first)

- **A reverse branch can't just be switched off.** Turning off Fe²⁺ reduction "because there is no Fe²⁺" lets the anodic Tafel tail run at i0·exp(αfε) even 0.9 V below E°. A lone floating Fe ladle then corrodes at about 20 A/m² in zero field. The film form fixes it: the product's surface concentration builds up and self-limits the rate.
- **A product removal limit also needs a phase cap.** RE plating onto bare Fe with a small LR (solid-state uptake only) never turned on. Its surface activity could exceed 1 without bound, when in reality pure RE would have nucleated. With `capR` the reaction gap is the real ~1.8 V.
- **A ladle between the electrodes goes bipolar only when the bath drop across it exceeds its reaction gap.** In a 4.5"-crucible toy cell with κ = 1.5 S/cm and an 8 mm Fe rod, that happens near 8 V and never behind the cathode. Phoenix saw corrosion and plating between the electrodes, so this is a quantitative constraint on their field: ladle size × bath field ≳ 1.8 V.

## Next

- RE²⁺ shuttle carried on the gas-driven flow (species.ts) instead of a fitted δ.
- Gas swept onto the metal at very short gaps (the RI 9504 collapse below 3 cm).
- Real F⁻ speciation (stepwise NdCl_xF_y constants) when data exist.
- Alkali co-deposition limit (Li at the cathode potential).
- `current2d`: a conductivity field for the anode bubble layer; 3-D variant for immersion end effects (axisymmetric now in `axisym.ts`).
- Fluoride salts (NdF3, BaF2, LiF-NdF3 mixtures) for the oxide-fluoride cells.
