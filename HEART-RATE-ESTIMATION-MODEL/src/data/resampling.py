from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


def target_sample_count(duration_sec: float, target_hz: float) -> int:
    """Return samples on a grid from 0 through the last available time."""

    if target_hz <= 0:
        raise ValueError("target_hz must be positive")
    if not np.isfinite(duration_sec) or duration_sec < 0:
        return 0
    return max(1, int(np.floor(float(duration_sec) * float(target_hz))) + 1)


def regular_time_grid(duration_sec: float, target_hz: float) -> np.ndarray:
    count = target_sample_count(duration_sec, target_hz)
    return np.arange(count, dtype=float) / float(target_hz)


def anti_alias_resample_uniform(
    values: np.ndarray,
    source_hz: float,
    target_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Anti-alias resample a uniformly sampled series onto a target-Hz grid."""

    series = np.asarray(values, dtype=float).reshape(-1)
    if series.size == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    if source_hz <= 0 or target_hz <= 0:
        raise ValueError("source_hz and target_hz must be positive")

    duration = (series.size - 1) / float(source_hz)
    target_time = regular_time_grid(duration, target_hz)
    if target_time.size == 0:
        return np.empty(0, dtype=float), target_time

    finite = np.isfinite(series)
    if not finite.any():
        return np.full(target_time.shape, np.nan, dtype=float), target_time
    if not finite.all():
        source_time = np.arange(series.size, dtype=float) / float(source_hz)
        series = interpolate_to_grid(source_time, series, source_time)

    ratio = Fraction(float(target_hz) / float(source_hz)).limit_denominator(1000)
    resampled = resample_poly(series, ratio.numerator, ratio.denominator)
    if resampled.size != target_time.size:
        source_time = np.arange(resampled.size, dtype=float) / float(target_hz)
        resampled = interpolate_to_grid(source_time, resampled, target_time)
    else:
        resampled = resampled.astype(float, copy=False)
    return resampled[: target_time.size], target_time


def interpolate_to_grid(
    source_time: np.ndarray,
    values: np.ndarray,
    target_time: np.ndarray,
    *,
    nearest: bool = False,
) -> np.ndarray:
    source = np.asarray(source_time, dtype=float).reshape(-1)
    series = np.asarray(values, dtype=float).reshape(-1)
    target = np.asarray(target_time, dtype=float).reshape(-1)
    if target.size == 0:
        return np.empty(0, dtype=float)
    finite = np.isfinite(source) & np.isfinite(series)
    if not finite.any():
        return np.full(target.shape, np.nan, dtype=float)
    source = source[finite]
    series = series[finite]
    order = np.argsort(source)
    source = source[order]
    series = series[order]
    unique_time, unique_idx = np.unique(source, return_index=True)
    source = unique_time
    series = series[unique_idx]
    if source.size == 1:
        return np.full(target.shape, series[0], dtype=float)
    if nearest:
        right = np.searchsorted(source, target, side="left")
        left = np.clip(right - 1, 0, source.size - 1)
        right = np.clip(right, 0, source.size - 1)
        use_right = np.abs(source[right] - target) < np.abs(target - source[left])
        indices = np.where(use_right, right, left)
        return series[indices].astype(float, copy=False)
    return np.interp(target, source, series, left=np.nan, right=np.nan).astype(float, copy=False)


def resample_binary_channel_first(array: np.ndarray, target_length: int) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim == 2 and arr.shape[-1] == 1:
        arr = arr.T
    if arr.shape[-1] == int(target_length):
        return (arr >= 0.5).astype(np.float32)
    old_x = np.linspace(0.0, 1.0, arr.shape[-1], dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, int(target_length), dtype=np.float32)
    indices = np.clip(np.round(new_x * (arr.shape[-1] - 1)).astype(int), 0, arr.shape[-1] - 1)
    return (arr[:, indices] >= 0.5).astype(np.float32)
