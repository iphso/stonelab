# Cold-plate validation data, survey of 2026-12-15

Follow-up to `DATA_SOURCES.md` (2026-12-06). The search covered single-phase liquid cold plates:
serpentine or battery-style plates, parallel/manifold plates, minichannels at Re 1e3-1e4, and pin-fin plates.
Cases already in use or already surveyed are not repeated (Qu & Mudawar 2002, Qu 2006, Boutin 2016, Ames
pin fins, Shantia & Streicher 2022, USU plenum, ERCOFTAC 006/052, Ruck & Arbeiter).

**"Verified"** means I fetched the document from this machine and read numbers in it. Anything else is
marked "not fetched" with the reason.

## Best 3 to do next

1. **Forrest (MIT PhD 2014): wide, shallow 29:1 channel heated on one side, water, Re 3 800-58 000.**
   Thesis Appendix C, Table C1, has 201 local Nu points, each with its own uncertainty. I verified the
   table. The geometry is a straight rectangular duct, which is trivial on a Cartesian grid. This is the closest public
   match to a battery-plate channel in the transitional and turbulent range. It tests the turbulence
   model and wall treatment under asymmetric heating, the case where Dittus-Boelter fails.
2. **Hu (UMD PhD 1993): liquid-cooled offset-strip-fin cold plates.** There are 7 aluminium plates with
   fin geometry in a table. Water and PAO cover Pr 3-150 and Re about 10-2 500. Appendix E has 511
   tabulated runs (Re, Pr, q", LMTD, j, Δp, f). Δp was measured with taps across the fin array, so
   no header losses are mixed in. I verified the tables. Offset strips are rectangular, so they fit a
   Cartesian grid exactly. Start with a periodic unit cell (as in `periodic_array/`), then the full plate.
   This stands in for target 4 (pin/strip fins).
3. **Al-Neama et al. (ATE 2017): copper serpentine minichannel plates (1 × 2 mm channels), water.**
   It has one straight and three multi-path serpentine designs, with all dimensions in drawings and the
   base thickness given. Measured Δp, Nu_avg and R_th against flow rate are shown in plots only, so they
   must be digitized. A published COMSOL comparison gives Δp within 9-13 % and Nu within about 6 %.
   This is the best open serpentine case with full geometry that I found. The 180° turns are
   rectangular, with small fillets.

No new public dataset with **measured per-channel flow** in a liquid manifold/parallel-channel plate
(target 2) turned up. Boutin 2016 is still the only one.

---

## Ranked candidates

### 1. Forrest, Hu, Buongiorno & McKrell: high-aspect-ratio minichannel heated on one side

- **Citation:** E. C. Forrest, *Study of turbulent single-phase heat transfer and onset of nucleate
  boiling in high aspect ratio mini-channels to support the MITR LEU conversion*, PhD thesis, MIT
  Nuclear Science & Engineering, 2014, hdl:1721.1/92100.
  Companion paper: Forrest, Hu, Buongiorno, McKrell, "Convective heat transfer in a high aspect ratio
  minichannel heated on one side", *J. Heat Transfer* 138(2), 2016, doi:10.1115/1.4031646
  (DOE accepted manuscript at OSTI 1295764).
- **Data:** thesis PDF (12.3 MB, 425 pp)
  https://dspace.mit.edu/server/api/core/bitstreams/9a953d65-ca45-4d70-bb15-582458d913b8/content.
  Manuscript: https://www.osti.gov/servlets/purl/1295764 (1.2 MB).
- **Status: verified.** Table C1, "Local Single-Phase Heat Transfer Data for Fully Developed Flow
  Conditions", has 201 rows. Columns are P_avg, G, q″, z⁺, T_b,loc, T_w,loc, Pr, Re, εRe, Nu and εNu. Re runs
  from 3 765 to 57 996. Example row: G = 1 538 kg/m²s, q″ = 98.2 kW/m², Re 7 433, Nu 61.6 ± 4.4.
- **Licence:** MIT thesis copyright, readable and citable; do not redistribute the PDF. The paper is
  ASME copyright, and the DOE manuscript is public.
- **Geometry:** gap 1.96 mm, width 55.9 mm (D_h 3.79 mm, AR 29:1). Channel length 482.6 mm, heated
  length 304.8 mm, heated width 51.0 mm. The heater is a resistively heated 316 SS plate with 18 type-E
  thermocouples on its back face, and the wall temperature is corrected through the plate. The inlet and
  exit transitions are wire-EDM contractions; they are shown in thesis drawings (Fig. 35) but their
  dimensions are not tabulated. The heater plate thickness is in the thesis text and figures, not in a
  table. The data are for fully developed flow, so the inlet detail matters little.
- **Measured:** local Nu at 7 axial stations per run (z⁺ 43-84), Pr 2.2-5.5, G 750-6 000 kg/m²s,
  q″ about 100-200+ kW/m². Friction factor against Re: transition starts at Re 3 500-4 000, and the
  turbulent data follow Blasius when a laminar-equivalent diameter is used. Friction is given only in
  Fig. 83, so it would need digitizing.
- **Uncertainty:** Nu typically ±10 % (95 % confidence), listed per point. Differential pressure ±0.0017 bar.
- **Cartesian difficulty:** very low. The channel is a straight rectangular duct, heated on one wall
  with a uniform flux (or conjugate through the SS plate). Use a periodic or long developing section.
- **CFD on the same case:** the author used STAR-CCM+ (standard k-ε, coarse mesh) for design only,
  with no validation table. Correlation comparison: Gnielinski fits the transition region, and the
  authors' own correlation has a mean absolute error of 4.9 % for 4 000 < Re < 70 000.

### 2. Hu: offset-strip-fin liquid cold plates (7 geometries, water + PAO)

- **Citation:** Sen Hu, *Heat transfer and pressure drop of liquid cooled offset fin heat exchangers*,
  PhD dissertation, University of Maryland, 1993 (adviser K. E. Herold).
- **Data:** https://drum.lib.umd.edu/bitstream/1903/20237/1/1171090.pdf (9.4 MB, 210 pp, scanned with
  OCR).
- **Status: verified.**
  - Appendix E, "Summary of Experimental Results", has 511 runs in Tables E.1-E.7, one table per plate.
    Columns are Run, fluid, T_avg, Pr, Re, q″ (W/cm²), LMTD, j, Δp (kPa) and f. There are 178 water runs,
    with Re up to about 2 500. Example: PAO run P1-20-1 has Re 147, q″ 6.84 W/cm², j 0.0121, Δp 77.9 kPa,
    f 0.257.
  - Table 3-1 gives the fin geometry. Plate 4, for example: t = 0.152 mm, l = 3.33 mm, h = 3.84 mm,
    s = 1.28 mm.
  - Table 3-2 gives the burr occurrence per plate (8-40 %).
  - The OCR has a few broken digits, such as "1 88" for 188, so check rows against the scan.
- **Licence:** the dissertation is author's copyright and openly accessible on DRUM; cite it.
- **Geometry:** aluminium; the fin array is vacuum-brazed between two cover plates. The plate is
  508 × 305 mm with nine equally spaced 7.6 × 1.5 mm ribs (Fig. 3-1). Inlet and outlet come through
  tube fittings at 90°. Pressure taps A-B span the fin array and A-C measure the transverse difference.
  The plate is heated on one side by a flat heater, and the other faces are insulated.
- **Missing:** cover plate thickness and header/port dimensions are only in the figure, which is a poor
  scan. That matters little if only the core j and f are compared. Burrs (about 0.4 mm) block 8-40 % of
  the fin passages, so plates 4 and 7 (8-10 %) are the cleanest.
- **Measured:** Colburn j and Darcy-type f against Re. Water: Pr 3-8. PAO: Pr up to 150. Re about
  10-2 500. Surface temperatures are also used to check the author's numerical conduction model.
- **Uncertainty:** j ±6-7 % and f ±3.7-6.5 % typical, rising to about ±25 % at Re about 12 (Appendix B).
- **Cartesian difficulty:** low to medium. The geometry is entirely rectangular. The thin fins
  (0.10-0.15 mm against 1-1.6 mm spacing) need about 4+ cells across the fin, or a solid treatment of
  fins under one cell thick. A periodic unit cell is the natural first step.
- **CFD on the same case:** none for these liquid plates that I found. Offset-strip-fin CFD against Kays
  & London (air) is common, so the Pr effect would be new. The author's own surface-contribution model
  claims ±20 %.

### 3. Al-Neama, Kapur, Summers & Thompson: serpentine minichannel heat sinks

- **Citation:** *Applied Thermal Engineering* 116 (2017) 709-723,
  doi:10.1016/j.applthermaleng.2017.02.001.
- **Data:** accepted manuscript at
  https://eprints.whiterose.ac.uk/111922/1/ATE%202017%20Serpentine%20microchannel%20heat%20sink%20accepted.pdf
  (2.2 MB).
- **Status: verified for geometry and method; results are in plots only.** The supplementary data
  (Elsevier SD) hold loss-coefficient and uncertainty tables (SD Tables 1, 3 and 4), not the results.
  - The author's PhD thesis (Leeds 2018,
    https://etheses.whiterose.ac.uk/id/eprint/20318/1/AL-Neama_A.%20F.%20M._Mechanical%20Engineering_PhD_2018.pdf)
    is 28 MB, over the download limit, so I did not fetch it. It may contain tables; check it by hand.
- **Licence:** CC BY-NC-ND 4.0 (accepted manuscript).
- **Geometry:** copper (k = 388 W/mK), 45 × 41 mm footprint, base plate H_b = 3.5 mm, total thickness
  5.5 mm (straight) or 6.5 mm (serpentine).
  - The straight design (SRM) has 12 channels, 1 mm wide, 2 mm deep and 21 mm long, with 1 mm walls,
    fed by tapered trapezoidal manifolds.
  - The single-, double- and triple-path serpentine designs (SPSM, DPSM, TPSM) are dimensioned in
    Figs. 2-3, with bend radius r1 = 1.5 mm.
  - The cover is acrylic with 5 mm holes and tee-union tubes of 2.5 mm ID and 25 mm length. The SRM
    plenum area is 79.64 mm².
  - Roughness is 1.15 ± 0.15 µm.
  - Heat comes from two TO-247 film resistors through a thermal pad (2.2 W/mK) under the base.
  - Four thermocouples sit 1.75 mm below the channel base.
- **Measured:** total Δp between the inlet and outlet plenums; T_in, T_out and base temperatures; Nu_avg
  and R_th against Q of about 0.05-1.0 L/min at 50, 75 and 100 W, water at 20 °C. The flow is laminar to
  low-turbulent in the channels.
- **Uncertainty:** SD Table 3 (geometry ±0.3-0.6 %). Heat loss is about 8 %.
- **Cartesian difficulty:** low to medium. Channels are rectangular and the 180° turns are rectangular
  apart from 1.5 mm fillets. The trapezoidal manifolds of the straight design need staircasing, and the
  ports enter vertically through the cover.
- **CFD on the same case:** the authors used COMSOL 5.2 (k-ω, Wilcox), with Δp within 9-13 % and Nu_avg
  within about 6 % of the experiment. Nu agrees with Lee & Garimella (laminar) within 7 % and with
  Dittus-Boelter (turbulent) within about 12.5 %.

### 4. Pierson et al.: additively manufactured multi-tier liquid cooler (CAD + raw data)

- **Citation:** S. Pierson, Q. Wu, X. Li, H. Pandey, E. Weems, H. A. Mantooth, H. Hu, "Additively
  manufactured lightweight hybrid multi-tier liquid cooler for 10 kV SiC MOSFET power module", preprint
  doi:10.31224/7304. Dataset: Dryad, 2026, doi:10.5061/dryad.2rbnzs84t.
- **Status:** metadata verified through the Dryad API (CC0-1.0). The single zip is 8.6 GB, so I did
  not download it.
- **Contents:** STEP, SolidWorks and eDrawings CAD of the manifold, core and assembly, so the geometry
  is complete by construction. There are 11 LabVIEW .lvm files per cooler at 100-600 mL/min in 50 mL/min
  steps, 150 W, with Δp and thermal resistance, plus FLIR IR sequences. There are two variants: a
  machined Al-6061 manifold and an SLS PA12-CF manifold, both on a DMLS AlSi10Mg core.
- **Uncertainty:** not stated on the landing page.
- **Cartesian difficulty:** high. The AM core and multi-tier manifold need STEP import (see
  `geometry_import/`). This is the case for testing the import path against measured data.
- **CFD on the same case:** unknown; check the preprint.

### 5. Evcimen, Markal & Avci: micro-pin-fin heat sinks, laminar (Micromachines 2026)

- **Citation:** *Micromachines* 17(4) 416, 2026, doi:10.3390/mi17040416. CC BY 4.0.
- **Status:** I fetched the page and saw that the tables exist; I did not transcribe the numbers.
  - Table 4 gives experimental and CFD Nu, f and Δp at G = 500 and 750.
  - Table 6 gives pumping power (Δp = PP/Q) for 4 designs × 6 mass fluxes.
  - Table 8 gives Nu_avg and f against G, power and T_in.
  - A supplementary "Dataset_file" (Table S1) is listed.
- **Geometry:** copper, 42 × 18 × 2 mm, 40 × 16 mm active area. Pins are square, 0.5 mm wide and 0.2 mm
  high, with uniform or graded layouts. Pitch and layout are given only in figures; base thickness and
  plenum dimensions are not in the text.
- **Measured:** DI water, G 500-750 kg/m²s (Re 234-327), 100 W (153 kW/m²).
- **Uncertainty:** Nu 2.4-2.7 %, f about 5.4 %.
- **Cartesian difficulty:** low, since the pins are square. The geometry is incomplete, though.
- **CFD on the same case:** ANSYS Fluent 2022R1 (k-ε with enhanced wall treatment, chosen over SST),
  about 3.5-3.9 M cells. Mean absolute error is 2.8 % for Nu and 8.4 % for f.

### 6. Ozguc et al.: topology-optimized cold plate with a uniform 1.2 mm pin-fin benchmark (Purdue)

- **Citation:** *Applied Thermal Engineering* 258 (2025) 124741, doi:10.1016/j.applthermaleng.2024.124741.
  The accepted manuscript is on Purdue e-Pubs (coolingpubs/440); its embargo ended 2026-11-06.
- **Status: not fetched.** Cloudflare blocked automated access (HTTP 403); a browser download should work.
- **Reported:** a multi-chip module with 8 heat sources and off-centre ports. A benchmark plate with
  uniformly distributed 1.2 mm pins is compared with a topology-optimized plate. The model-experiment
  mean absolute percentage error is 5.5 % for Δp and 9.7 % for R_th.
- **To check:** whether the geometry, including the TO shape, is given in full, and whether values are
  tabulated.

### 7. Elsharnoby / Osman, El-Zoheiry & Nada: serpentine, parallel and wavy minichannel water cold plates

- **Citation:** *Alexandria Engineering Journal* 60(5) (2021) 4451-4459 (Elsevier, open access).
- **Status: not fetched** (ScienceDirect and DOAJ both returned 403).
- **Reported:** thermal resistance, Nu and Δp against flow for 3 layouts.
- **CFD on the same case:** a later serpentine V-rib study validated against its Nu with deviations of
  1.8-15 %, which makes it a code-to-code anchor if the geometry is complete. Check in a browser.

### 8. Gambill & Bundy: thin rectangular aluminium/nickel channels, water (ORNL-3079, 1961)

- **Data:** https://digital.library.unt.edu/ark:/67531/metadc869563/m2/1/high_res_d/4033513.pdf
  (9.7 MB, open access).
- **Status: verified.** It is mostly burnout data. Tables 3-4 give burnout conditions and results, and
  Table 8 gives temperatures for the spacer tests.
- **Geometry:** gap 0.043-0.057 in, heated length 12-18 in.
- **Measured:** friction agrees with the Moody chart, and the non-boiling h comparisons are largely in
  figures.
- **Verdict:** low value next to Forrest.

## Code-to-code only (no experiment)

- **Jayarajan & Azimov, *Energies* 16(14) 5243 (2023)**, doi:10.3390/en16145243. This is a zig-zag
  serpentine battery plate, 340 × 310 × 5 mm, with 9 channels.
  - An independent Fluent reproduction exists:
    https://github.com/lordkunkun/coldplate-cfd-reproduction (code MIT, data CC BY 4.0).
  - Result: Δp 9 386 Pa in the paper against 9 551 Pa in the reproduction (+1.8 %), and T_max +1.0 %.
    The surface temperature standard deviation was not reproduced (+26 %).
  - This is a usable battery-style geometry for a three-code comparison (paper, Fluent, ours).
- **Curl & Hu, Dryad doi:10.5061/dryad.k0p2ngfp5** (also Hugging Face `UARK-NED3/ColdPlate-CFD-2000sims`,
  CC0). It holds 2 000 Fluent SST runs of a dual-chip pin-fin cold plate, with Δp and temperatures.
  The zip is 1.4 GB, and the geometry dimensions are not on the landing page.

## Looked at and rejected

| Source | Why rejected |
|---|---|
| Alvarez, MIT BSc thesis 2024 (iPEBB indirect cooling) | Verified. Its "pressure" is a contact-pressure mat; there is no Δp and no internal cold-plate geometry, and no link is given for the "public" dataset. |
| Panchal et al., ATE 2017 (Waterloo, CC BY-NC-ND) | Verified. Commercial cold plates with no internal geometry; battery-surface temperatures only, no Δp. |
| Kanbur et al., ICHMT 2023 (DTU, CC BY) | Verified. A pillar pin-fin cavity (44 × 44 × 4 mm, 91 × Ø2.3 mm pins, 3.5 mm ports, SS316L) looked promising, but the runs were not steady, the flux is low (1 kW/m²), and the data are "on request". |
| Garach, Pretoria MEng 2014 (rectangular microchannels, transitional) | Verified. Results are in plots only; the appendices hold calibration and uncertainty, not data. |
| Electronics Cooling double-sided cold plate (2023/2025) | No dimensions; Δp in figures only. |
| NASA TFAWS07-1024 "isothermal coldplate" | Verified. Analysis only (TAS), no measurements. |
| Mendeley `gwnt75p22n` (microchannel model) | An analytical/numerical model, not measurements. |
| Jones, Lee & Garimella, IR micro-PIV flow distribution | Withdrawn; laminar (Re 10-100); per-channel data not tabulated. |
| Hawaii micro-pin-fin thesis; Purdue IRACC manifold paper; UTA and McMaster cold-plate theses | Blocked by bot protection (Cloudflare or 403); not assessed. Worth a manual browser look, especially the Purdue IRACC per-channel water distribution and the Hawaii single-phase pin-fin data. |

## Notes

- Target 2 (per-channel flow) remains the gap. The few liquid experiments that exist show the
  distribution in plots only, or used two-phase flow.
- The 29:1 channel (Forrest) plus the serpentine turns (Al-Neama) together cover the two physics
  ingredients of a battery plate: a turbulent or transitional wide shallow passage, and turn losses.
  A whole battery plate with measured wall temperatures and published geometry was not found.
