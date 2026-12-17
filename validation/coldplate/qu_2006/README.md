# Rung 12: Qu, Mudawar, Lee & Wereley (2006), adiabatic single microchannel (preliminary)

Source: J. Electronic Packaging 128 (2006) 1-9 (open PDF). One 222 x 694 um x 120 mm channel between
6.35 mm wide shallow plenums; dp measured between the deep plenums at Re 196, 1021, 1895, 2215
(Fig. 12), micro-PIV centre-line velocity (Fig. 8). Model: `src/coldplate/cases/qu2006.ts`, the
paper's domain (half inlet shallow plenum with fully developed inlet, channel, outlet shallow plenum),
half width with a symmetry plane, 132 x 26 x 20 cells, steady laminar, constant properties.
Run script: `run_q06.ts` (2026-11-24, commit after 4746553).

Digitized Fig. 12 (this work; triangle centre = erosion core + h/6): dp = 0.186, 0.964, 1.981, 2.424
bar (positions recovered at Re 193, 1021, 1894, 2218). Paper uncertainty: dp 3.5%, flow rate 4%.

| Re | measured dp (bar) | model, shallow-to-shallow, 25 C (bar) | flow converged |
|---|---|---|---|
| 196 | 0.186 | 0.173 | yes (452 its) |
| 1021 | 0.964 | 0.969 | yes (258 its) |
| 1895 | 1.981 | 1.941 | **no** (4000 its) |
| 2215 | 2.424 | 2.332 | **no** (4000 its) |

Caveats that keep this preliminary:
- **Water temperature is not given** ("room temperature"). At fixed Re, dp scales with mu^2: matching
  the authors' fully developed centre-line velocity implies ~21.5 C, matching the micro-PIV value
  ~27 C. That is about +-13% on the predicted dp, larger than the 3.5% measurement uncertainty, so
  this rung cannot discriminate at better than ~15%.
- Deep-to-shallow contraction and shallow-to-deep expansion (outside the domain) are not added; by the
  paper's Table 2 they are small at these plenum velocities but not yet computed here.
- At Re 1895 and 2215 the steady solver does not settle. The likely cause is real unsteadiness of the
  jet expanding into the outlet plenum (and the inlet vortices the paper reports); the steady scheme
  is outside its model form there. Values are reported but are not validation evidence.
- Centre-line velocity: the model's fully developed u_c (0.961 m/s at Re 196, 25 C) sits between the
  authors' model (~1.05) and their micro-PIV (~0.93), consistent with the temperature ambiguity. The
  inlet overshoot the paper reports at Re 1895 (+4% at x' = 2 cm) is barely present here (+0.3%).
