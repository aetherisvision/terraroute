from __future__ import annotations

import pytest
from sweep_fixtures import write_minimal_sweep


@pytest.fixture(scope="session")
def sweep_dir(tmp_path_factory):
    """Small mixed-grid sweep used by contract tests."""
    out = tmp_path_factory.mktemp("sweep") / "export"
    write_minimal_sweep(out, n_configs=12, seed=0)
    return out
