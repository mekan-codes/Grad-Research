from __future__ import annotations

import numpy as np

from scripts.train_tinyppg_artifact_detector import parse_kernel_sizes
from src.artifact.cropper import CropperConfig, crop_artifact_regions
from src.artifact.tinyppg_wrapper import extract_model_kwargs
from src.data.resampling import anti_alias_resample_uniform, resample_binary_channel_first


def test_ppg_dalia_64hz_window_resamples_to_25hz_duration_and_count() -> None:
    source = np.sin(2.0 * np.pi * 1.2 * np.arange(1920, dtype=float) / 64.0)

    values, time = anti_alias_resample_uniform(source, source_hz=64.0, target_hz=25.0)

    assert values.shape == (750,)
    assert time.shape == (750,)
    assert np.isclose(time[0], 0.0)
    assert np.isclose(time[-1], 749.0 / 25.0)


def test_tinyppg_label_resampling_preserves_binary_labels() -> None:
    labels = np.zeros((1, 1920), dtype=np.float32)
    labels[:, 960:] = 1.0

    resampled = resample_binary_channel_first(labels, target_length=750)

    assert resampled.shape == (1, 750)
    assert set(np.unique(resampled).tolist()) <= {0.0, 1.0}
    assert resampled[0, 0] == 0.0
    assert resampled[0, -1] == 1.0


def test_tinyppg_checkpoint_metadata_round_trips_kernel_sizes() -> None:
    state = {
        "model_kwargs": {"kernel_sizes": [31, 15, 7]},
        "architecture_metadata": {"target_hz": 25.0, "target_length": 750},
    }

    assert extract_model_kwargs(state) == {"kernel_sizes": [31, 15, 7]}
    assert parse_kernel_sizes("31,15,7") == [31, 15, 7]


def test_longest_clean_policy_rejects_short_or_low_clean_windows() -> None:
    ppg = np.arange(750, dtype=np.float32)
    cfg = CropperConfig(
        mode="longest_clean",
        min_clean_samples=200,
        min_output_samples=200,
        min_clean_fraction=0.3,
        empty_policy="abstain",
    )

    short_clean = np.ones(750, dtype=bool)
    short_clean[0:199] = False
    rejected_short = crop_artifact_regions(ppg, short_clean, cfg)

    assert rejected_short.signal.size == 0
    assert rejected_short.metadata.accepted is False
    assert rejected_short.metadata.reject_reason == "longest_clean_too_short"

    low_fraction = np.ones(750, dtype=bool)
    low_fraction[10:220] = False
    rejected_fraction = crop_artifact_regions(ppg, low_fraction, cfg)

    assert rejected_fraction.signal.size == 0
    assert rejected_fraction.metadata.accepted is False
    assert rejected_fraction.metadata.reject_reason == "clean_fraction_too_low"

    accepted_mask = np.ones(750, dtype=bool)
    accepted_mask[100:350] = False
    accepted = crop_artifact_regions(ppg, accepted_mask, cfg)

    assert accepted.signal.size == 250
    assert accepted.metadata.accepted is True
