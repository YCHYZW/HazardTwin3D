"""The installed scheduler must be able to launch its worker by file path."""
import subprocess
import sys

from hazardtwin3d.evaluation.settings import ROOT


def test_worker_entry_point():
    result = subprocess.run(
        [sys.executable, str(ROOT / "evaluate.py"), "--help"],
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert "--dataset" in result.stdout
