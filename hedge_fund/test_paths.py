import os
import subprocess
import sys
from pathlib import Path


def test_paper_directory_can_be_configured(tmp_path):
    env = os.environ | {"HEDGE_FUND_PAPER_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", "from hedge_fund.paths import PAPER_DIR; print(PAPER_DIR)"],
        check=True,
        capture_output=True,
        env=env,
        text=True,
    )

    assert Path(result.stdout.strip()) == tmp_path
