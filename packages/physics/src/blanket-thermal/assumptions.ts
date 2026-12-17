// The model's assumptions, in one exported list so the demo can show them next to the
// numbers. Grouped: geometry, heating, conduction, coolant, limits, scope.
export const ASSUMPTIONS: string[] = [
  // geometry
  "G1 First-wall contour is a Miller D; the default is the example vessel (R0 4.5 m, a 1.3 m, kappa 1.6, delta 0.4: 10 cm outside the example plasma).",
  "G2 Each poloidal station is a planar 1-D radial slab. Curvature only enters the layer volumes (exact offset-band integral) and the channel flow area; conduction area growth through the 8 cm wall (<= ~7%) is neglected, which is slightly conservative for the inner wall.",
  "G3 The channel is a toroidally continuous 2 cm annular gap: no ribs, no 18 support columns, no ports. Flow area 2 pi R t, so the velocity varies as 1/R around the loop.",
  "G4 Divertor excluded (Sorbom: separate channels and pumps). The channel covers the whole first-wall contour.",
  // heating
  "H1 Per-region nuclear heating (MW) comes from a neutronics run (default: round example values at 500 MW). It scales linearly with fusion power, or with an explicit neutron wall loading.",
  "H2 When the build changes, heating density (W/m^3) is held at the reference run's value (mode 'density'), so region MW scale with layer volume. This ignores the change in attenuation; rerun neutronics for big edits.",
  "H3 Within each layer, q''' falls as exp(-depth/lambda), lambda = 10 cm by default, normalised so the layer total is exact. This shape is an ASSUMPTION (OpenMC gives totals only); sensitivity lambda = 2 cm..inf moves the peak Inconel by ~3 K.",
  "H4 Heating is poloidally uniform by default (f = 1 + A cos theta, A = 0). Outboard-peaked A = 0.3 adds ~45 K to the peak Inconel.",
  "H5 Plasma surface flux = 30% of (alpha + 40 MW aux) spread uniformly over the first wall (Sorbom 2015's assumption). No transients, ELMs or disruptions.",
  "H6 Channel FLiBe heating goes straight into the bulk coolant (it does not load the wall films).",
  // conduction
  "C1 Steady state. Conduction is exact for the given k(T) and source (Kirchhoff transform); no spatial discretisation.",
  "C2 Unirradiated conductivities: W (ITER MPH fit), Inconel 718 (linear fit to the Special Metals datasheet), Be (CRC table fit). Irradiation lowers W and Be conductivity; not modelled. These tables were recalled, not re-read from the source in this session.",
  "C3 W tiles perfectly bonded to the inner VV by default (Sorbom's implied assumption). A 10 kW/m^2K contact adds ~45 K to the W, not to the Inconel.",
  "C4 Outer VV face: convective to the bulk blanket at 850 K with h = 500 W/m^2K (order of magnitude: Dittus-Boelter at 0.2 m/s over a ~0.4 m hydraulic diameter). Sorbom fixed it at 1000 K; either way the peak Inconel moves by < 2 K.",
  // coolant
  "F1 FLiBe properties: Romatoski & Hu 2017 set (recalled; mu and cp identical to ORNL-4658 Table 8.1, which was verified from the local copy; rho +1.5%, k +10% vs ORNL). cp constant, so enthalpy = cp T.",
  "F2 Film coefficient: Dittus-Boelter (heating, Pr^0.4) on Dh = 2 x gap, properties at the local bulk temperature; same h on both channel walls. No Sieder-Tate wall-viscosity correction (conservative here: the wall is hotter, so mu_wall < mu_bulk). Uncertainty +-15% (Ambrosek 2009, FLiNaK in Inconel).",
  "F3 Fully developed flow everywhere: no entrance-length enhancement, no asymmetric-heating correction for the one-side-loaded gap.",
  "F4 Pump inlet at the top; flow splits into inboard and outboard branches that exhaust at the bottom into the bulk tank (Sorbom Fig. 29). Split set by equal branch pressure drop.",
  "F5 Pressure drop: Petukhov smooth-wall friction plus K = 1.5 lumped minor losses (manifolds unknown). Hydrostatic head cancels around the loop. Pump efficiency 0.8.",
  "F6 MHD: Hartmann and Stuart numbers reported as diagnostics only (FLiBe sigma 154 S/m, B = B0 x R0/R, default B0 11 T). No MHD pressure drop or turbulence suppression in the model; flagged if Re/Ha < 400 or N > 0.1.",
  "F7 Bulk blanket outlet is a lumped energy balance (blanket MW + heat through the outer VV); tank, shield and divertor heat are not included.",
  // limits
  "L1 FLiBe freeze 732.2 K (459.1 C, ORNL-4658).",
  "L2 Inconel 718 allowable 923 K (650 C), the commonly cited long-term limit for gamma''-strengthened 718. Sorbom accepted 1030 K by comparing to yield strength only; 718 is not code-qualified for this service, and irradiation (He from Ni) is not considered.",
  "L3 W recrystallisation 1473 K (1200 C); quoted onset ranges ~1150-1350 C depending on processing. Ductile-brittle transition (a lower bound) is not checked.",
  "L4 Channel velocity limit 2.0 m/s (Sorbom: flow-assisted corrosion).",
  // 2-D field (field2d.ts)
  "D1 2-D field: steady axisymmetric conduction in (R, Z) through the two solid bands (W + inner Inconel; Be + outer Inconel), on normal offsets of the first-wall contour, poloidally periodic; poloidal conduction and curvature included. The channel stays a 1-D bulk stream; the bands see it through the film coefficient and bulk temperature of the station they face.",
  "D2 Heating map sub-grid rule: the transport map's 2 cm cells are coarser than the 1 cm layers, so the map only sets each layer's poloidal distribution: the heating density of the map cells that overlap the layer's depth band, binned by nearest first-wall point. Each cell's heat is split by depth overlap, and plasma-side vacuum is excluded from its volume. The result is smoothed poloidally (default +-10 cm box; 0..40 cm moves the peak Inconel by ~+-6 K). Layer totals come from the per-layer tallies, and the depth profile within a layer is the exp(-depth/lambda) of H3.",
  "D3 The plasma surface flux stays poloidally uniform in 2-D too; the map carries nuclear heating only.",
  "D4 Two-point finite-volume fluxes: exact for the orthogonal offset mesh used here, second order in the cell size (verified on a manufactured axisymmetric solution). k(T) is taken at cell temperatures and converged by Picard iteration.",
  // scope
  "S1 Temperatures only: no thermal stress (W/Inconel CTE mismatch), creep-fatigue, corrosion or tritium.",
];
