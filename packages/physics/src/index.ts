// @stonelab/physics: StoneLab's live solvers in WebGPU compute. No rendering (@stonelab/render).
//
//   stack   the contract every solver meets (Sim, Domain, Field), the frame Scheduler, the
//           world's SurfaceMap, the shared pipeline store
//   grid    MAC grids, advection, vorticity, sparse activity
//   fire    combustion + solid fuel + spray, in a window that follows the fire (FireWorld)
//   liquid  ST-FLIP free-surface liquid, open sea, wakes (LiquidSim)
//   heat    conservative heat diffusion (HeatSolver; not yet a Sim: it submits per substep)
//   em      Maxwell's equations on a Yee grid in a PEC box (FdtdSolver), coupling into heat
//   rigid   rigid bodies by AVBD: SDF + sample-sphere contact, friction, colouring (CPU reference)
//   stencil shared structured-grid linear solvers: 7-point face operators, aggregation multigrid,
//           PCG / BiCGStab (f64 CPU) and the GPU f32 MG-preconditioned CG / BiCGStab
//
// Import a domain's barrel (`@stonelab/physics/fire`) or a module (`@stonelab/physics/fire/solver`).
export * from "./stack/index.js";
