# Solver3D phase 1: the 3D gas core, validated

Solver3D (`packages/physics/src/solver3d`, design in `docs/solver3d.md`) passes every phase-1 rung.
Numbers are in `results.md`; figures are `pipe180_profiles.png` and `laminar_convergence.png`.

- **Laminar, in the immersed cylinder, all second order.**
  - Poiseuille velocity: L2 error 4e-5 at 64 cells per diameter.
  - Uniform-wall-heat-flux Nu: within 0.012% of 48/11 at N = 64.
  - The viscous swirl mode's decay rate (cross-plane velocity at the curved wall, plus the
    pressure): within 0.054%.
  - Two fixes were needed to get there:
    - Nodes closer than a quarter cell to the wall are direct-forcing nodes, replacing the
      clamped Shortley-Weller stencil. The clamp had capped the velocity at first order in Linf
      and forced a 5x smaller time step.
    - Scalars live on fluid-centre cells only. Sliver cut cells had moved the Dirichlet wall and
      left the scalar first order.
- **Turbulent pipe at Re_tau = 180**, against the DNS of El Khoury et al. (2013).
  - The WALE LES converges onto the DNS: U_b+ -9.4% at N = 48, -1.4% at N = 64, +1.3% at N = 128.
  - At N = 128, the mean profile is within 0.27 wall units and the rms and shear peaks within 5%.
  - The axisymmetric k-omega SST at the same Re_b is -3.7%.
  - N = 64 (h+ = 5.6, 1.2 M cells, 4.4 GPU-minutes for 20 R/u_tau) is the cheapest grid inside 2%.
- **Cost on one RTX 5000 Ada (Node + Dawn).**
  - 18.6 ms per step per million cells once GPU-bound (above ~2 M cells); about 11-20 ms per
    step below that, where the CPU-side dispatch cost dominates.
  - 128 B of GPU memory per cell.
  - The Poisson solve is ~65% of a step at 8 M cells; `docs/solver3d.md` section 9 lists the next
    optimisations.

Reproduce (one GPU; runs go to `$SOLVER3D_RUNS`, default `./runs`, which is git-ignored):

    PYTHONPATH=src python3 validation/solver3d_phase1/run.py --cases poiseuille,swirl,pipe180 --gpu 1
    PYTHONPATH=src python3 validation/solver3d_phase1/run.py --report

The DNS profile in `data/` is CC-BY-4.0, from Zenodo 7352880 (see `data/README`).
