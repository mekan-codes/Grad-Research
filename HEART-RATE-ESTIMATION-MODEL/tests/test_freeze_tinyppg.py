from __future__ import annotations

from pathlib import Path

import torch

from src.artifact.tinyppg_wrapper import (
    assert_no_trainable_tinyppg_parameters,
    has_trainable_parameters,
    load_tinyppg,
)


def test_freeze_helper_detects_no_trainable_parameters() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU())
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    assert has_trainable_parameters(model) is False
    assert_no_trainable_tinyppg_parameters(model)


def test_real_tinyppg_loads_frozen_when_checkpoint_is_present(tinyppg_temp_checkpoint: tuple[Path, Path]) -> None:
    model_dir, checkpoint = tinyppg_temp_checkpoint
    loaded = load_tinyppg(model_dir=model_dir, checkpoint_path=checkpoint, device="cpu")

    assert loaded.model.training is False
    assert has_trainable_parameters(loaded.model) is False
    assert_no_trainable_tinyppg_parameters(loaded.model)
