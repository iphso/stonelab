import numpy as np
import pytest

from stonelab import Boundary, Heat2D, Heat2DConfig, stable_dt
from stonelab.reference import heat2d_reference_step


def test_stable_dt_for_square_cells() -> None:
    assert stable_dt(alpha=1.0, dx=1.0, dy=1.0) == pytest.approx(0.25)


def test_rejects_unstable_time_step() -> None:
    with pytest.raises(ValueError, match="unstable"):
        Heat2DConfig(alpha=1.0, dx=1.0, dy=1.0, dt=0.251)


def test_insulated_boundary_conserves_total_heat() -> None:
    u = np.zeros((9, 9), dtype=np.float64)
    u[4, 4] = 100.0

    sim = Heat2D(Heat2DConfig(alpha=1.0, dx=1.0, dy=1.0, dt=0.2))
    out = sim.run(u, steps=20)

    assert out.sum() == pytest.approx(u.sum())
    assert out[4, 4] < u[4, 4]
    assert out[4, 3] > 0


def test_fixed_boundary_keeps_edge_values() -> None:
    u = np.zeros((7, 7), dtype=np.float32)
    u[0, :] = 10
    u[-1, :] = 20
    u[:, 0] = 30
    u[:, -1] = 40
    u[3, 3] = 100

    sim = Heat2D(Heat2DConfig(alpha=1.0, dx=1.0, dy=1.0, dt=0.2, boundary=Boundary.FIXED))
    out = sim.step(u)

    np.testing.assert_allclose(out[0, :], u[0, :])
    np.testing.assert_allclose(out[-1, :], u[-1, :])
    np.testing.assert_allclose(out[:, 0], u[:, 0])
    np.testing.assert_allclose(out[:, -1], u[:, -1])


def test_run_zero_steps_returns_input_values() -> None:
    u = np.ones((4, 4), dtype=np.float32)
    sim = Heat2D(Heat2DConfig(alpha=1.0, dx=1.0, dy=1.0, dt=0.2))

    np.testing.assert_allclose(sim.run(u, steps=0), u)


@pytest.mark.parametrize("boundary", [Boundary.INSULATED, Boundary.FIXED])
def test_vectorized_solver_matches_scalar_reference(boundary: Boundary) -> None:
    rng = np.random.default_rng(42)
    u = rng.normal(size=(8, 9)).astype(np.float64)
    config = Heat2DConfig(alpha=0.7, dx=1.1, dy=0.9, dt=0.1, boundary=boundary)

    optimized = Heat2D(config).step(u)
    reference = heat2d_reference_step(u, config)

    np.testing.assert_allclose(optimized, reference, rtol=1e-12, atol=1e-12)
