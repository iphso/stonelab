import numpy as np

from stonelab.benchmarks.thermal3d import run_benchmark
from stonelab.scenarios import electronics_cooling_assembly


def test_electronics_cooling_assembly_fields_are_consistent() -> None:
    assembly = electronics_cooling_assembly(18)

    assert assembly.active.shape == (18, 18, 18)
    assert assembly.alpha.shape == assembly.active.shape
    assert assembly.source.shape == assembly.active.shape
    assert assembly.fixed_mask.shape == assembly.active.shape
    assert assembly.active.sum() > assembly.chip.sum() > 0
    assert assembly.cold_plate.sum() > 0
    assert np.all(assembly.alpha[assembly.active] > 0)


def test_thermal3d_benchmark_reports_large_run_metrics() -> None:
    result = run_benchmark(size=18, steps=2, dtype=np.dtype(np.float32), reference=True)

    assert result["backend"] == "numpy"
    assert result["cells"] == 18**3
    assert result["activeVoxels"] > 0
    assert result["msPerStep"] > 0
    assert result["cellUpdatesPerSecond"] > 0
    assert result["reference"]["maxAbsoluteError"] < 1e-4
