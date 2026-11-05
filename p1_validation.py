"""Run one selected long-duration P1 repeat pair in a Modal app."""

from modal_l4 import app
from p1_sweep import run_validation_batch, run_validation_pair


@app.local_entrypoint()
def validation_pair(
    model_format: str, workload: str, setting: str,
    concurrency: int, measured_seconds: int,
) -> None:
    """Launch both selected repeats sequentially."""
    run_validation_pair(model_format, workload, setting, concurrency, measured_seconds)


@app.local_entrypoint()
def validation_batch(pair_indices: str, measured_seconds: int) -> None:
    """Launch selected matrix repeat pairs sequentially."""
    run_validation_batch(pair_indices, measured_seconds)
