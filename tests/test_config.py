"""The API image has ONNX Runtime and no torch, so it can only load .onnx."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["docker-compose.yml", "render.yaml", "Dockerfile", "api/Dockerfile"])
def test_deployments_point_at_the_onnx_model(name):
    models = re.findall(r"outputs/models/\S+\.(\w+)", (ROOT / name).read_text())
    assert models and set(models) == {"onnx"}
