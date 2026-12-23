"""Run the two script-style suites, which exit non-zero when a check fails."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs/models/best_mobilenet_v2.onnx"


@pytest.mark.parametrize("script", ["test_webapp.py", "test_edge_cases.py"])
def test_script(script):
    pytest.importorskip("torch")
    if MODEL.read_bytes()[:20].startswith(b"version https://git-"):
        pytest.skip("model not downloaded: run git lfs pull")
    done = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
