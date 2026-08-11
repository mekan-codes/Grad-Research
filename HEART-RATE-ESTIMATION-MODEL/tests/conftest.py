from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Iterator

import pytest
import torch


@pytest.fixture()
def tinyppg_temp_checkpoint(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    project_root = Path(__file__).resolve().parents[1]
    model_dir = project_root.parent / "Tiny-PPG-master"
    model_file = model_dir / "model.py"
    if not model_file.exists():
        pytest.skip("TinyPPG model.py is not available")

    spec = importlib.util.spec_from_file_location("_tinyppg_test_model", model_file)
    if spec is None or spec.loader is None:
        pytest.skip(f"Cannot import TinyPPG model.py: {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model_kwargs = {"kernel_sizes": [31, 15, 7]}
    model = module.Model(**model_kwargs)
    checkpoint = tmp_path / "tinyppg_test_checkpoint.pth"
    torch.save(
        {
            "model_type": "tinyppg_artifact_detector",
            "model_state_dict": model.state_dict(),
            "model_kwargs": model_kwargs,
            "architecture_metadata": {
                "source_hz": 64.0,
                "target_hz": 25.0,
                "window_sec": 30.0,
                "source_length": 1920,
                "target_length": 750,
                "kernel_sizes": model_kwargs["kernel_sizes"],
            },
        },
        checkpoint,
    )
    yield model_dir, checkpoint
