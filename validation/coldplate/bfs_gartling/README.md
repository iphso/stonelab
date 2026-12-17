# Rung 8: backward-facing step, Re 800 (Gartling 1990)

Source: D. K. Gartling, "A test problem for outflow boundary conditions -- flow over a backward-facing
step", Int. J. Numer. Methods Fluids 11 (1990) 953-967. Channel 0 <= x <= 30, -0.5 <= y <= 0.5;
inflow u = 24 y (0.5 - y) on 0 <= y <= 0.5 (mean 1), wall below; Re = 800 (nu = 1/800); outflow at
x = 30. Reference (fine-grid finite elements): lower-wall reattachment 6.10, upper-wall separation
4.85 and reattachment 10.48.

Model: `run_bfs.ts <nx> <ny>` -- staggered SIMPLEC, van Leer deferred correction, steady, 2-D via
symmetry planes in z, outlet p = 0 at x = 30. Run 2026-11-25 (commit after 35ecdfc), f64 CPU, to
scaled residuals 1e-9. Positions are zero crossings of the near-wall u, linear between faces.

| Grid | lower reattach | upper separate | upper reattach | outer its | time |
|---|---|---|---|---|---|
| 120 x 20 | 5.345 | 4.164 | 9.740 | 1378 | 6 s |
| 240 x 40 | 5.829 | 4.608 | 10.286 | 2473 | 34 s |
| 480 x 80 | 6.014 | 4.779 | 10.398 | 5887 | 304 s |
| Richardson (observed order) | 6.13 (p 1.4) | 4.89 (p 1.4) | 10.43 (p 2.3) | | |
| Gartling (1990) | 6.10 | 4.85 | 10.48 | | |
| E (extrapolated - reference) | +0.5% | +0.8% | -0.5% | | |

A secondary corner eddy at the step (lower wall, separation at x ~ 0.08) is resolved on the two finer
grids.

**Status: passed** (extrapolated values within 1% of the reference on all three features; the
observed order below 2 on the lower wall reflects the streamwise resolution near the step, where the
coarse grid has cell Re ~ 100). The test suite runs the 120 x 20 and 240 x 40 grids
(`test/coldplate/bfs.test.ts`).
