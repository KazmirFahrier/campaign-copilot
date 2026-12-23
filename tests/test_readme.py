"""The README quotes numbers. They have to be the ones this checkout produces."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "campaign_copilot.duckdb"

#: The same seed gives different data on another NumPy: 2.5 changed how binomials are drawn.
#: Python 3.11 cannot install 2.5, so a warehouse built there is a different, equally valid one.
DESCRIBED_BY_README = np.__version__.startswith("2.5.")


@pytest.mark.skipif(not DB.exists(), reason="run `make warehouse`")
@pytest.mark.skipif(not DESCRIBED_BY_README, reason="README describes data from NumPy 2.5")
def test_the_channel_table_is_what_the_warehouse_says() -> None:
    """docs/AUDIT.md, R11-9. On failure, run `make readme` and read what changed."""
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "readme_table.py"), "--check"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert run.returncode == 0, run.stderr
