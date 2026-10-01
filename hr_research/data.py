from __future__ import annotations

import pickle
import re
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .training import sha256_file

FS = 64
WINDOW_SECONDS = 30
WINDOW_SAMPLES = FS * WINDOW_SECONDS
STEP_SECONDS = 15
LABEL_SECONDS = 8
LABEL_STEP_SECONDS = 2
FILTER_HZ = (0.9, 5.0)
SUBJECTS = tuple(f"S{i}" for i in range(1, 16))
PREPROCESSING_VERSION = "ppg-dalia-64-or-25hz-window-v2"


@lru_cache(maxsize=4)
def filter_coefficients(fs: int) -> np.ndarray:
    return butter(3, FILTER_HZ, btype="bandpass", fs=fs, output="sos")


def label_centers(count: int) -> np.ndarray:
    """PPG-DaLiA ECG labels cover [2i, 2i+8); their centers are 2i+4."""
    return 4.0 + LABEL_STEP_SECONDS * np.arange(count, dtype=np.float64)


def aggregate_label(labels: np.ndarray, start_s: float, stop_s: float) -> float | None:
    centers = label_centers(len(labels))
    selected = labels[(centers >= start_s) & (centers < stop_s)]
    selected = selected[np.isfinite(selected) & (selected >= 40) & (selected <= 220)]
    return float(np.median(selected)) if len(selected) >= 5 else None


def preprocess_window(raw: np.ndarray, fs: int = FS) -> np.ndarray | None:
    x = np.asarray(raw, dtype=np.float64).reshape(-1)
    if len(x) != fs * WINDOW_SECONDS or not np.isfinite(x).all():
        return None
    if np.ptp(x) < 1e-8:
        return None
    x = sosfiltfilt(filter_coefficients(fs), x)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return None
    return ((x - lo) / (hi - lo)).astype(np.float32)


def archive_subjects(archive: Path) -> dict[str, str]:
    with ZipFile(archive) as zf:
        found = {}
        for name in zf.namelist():
            match = re.search(r"(?:^|/)(S\d{1,2})/\1\.pkl$", name, re.I)
            if match:
                if match.group(1).upper() in found:
                    raise ValueError(f"Duplicate subject in archive: {match.group(1)}")
                found[match.group(1).upper()] = name
    return found


def prepare_subject(archive: Path, member: str, output: Path, fs: int = FS,
                    archive_sha256: str | None = None) -> dict:
    with ZipFile(archive) as zf:
        with zf.open(member) as handle:
            payload = pickle.load(handle, encoding="latin1")
    bvp = np.asarray(payload["signal"]["wrist"]["BVP"], dtype=np.float64).reshape(-1)
    labels = np.asarray(payload["label"], dtype=np.float64).reshape(-1)
    # Official labels use 8 s ECG intervals with a 2 s shift. The final label
    # should end at approximately the last BVP sample, allowing < 2 s slack.
    label_end = (len(labels) - 1) * LABEL_STEP_SECONDS + LABEL_SECONDS
    duration = len(bvp) / FS
    if abs(label_end - duration) >= LABEL_STEP_SECONDS:
        raise ValueError(f"{member}: label/BVP timelines disagree ({label_end} vs {duration} s)")
    if fs not in (25, 64):
        raise ValueError("Public-data preparation supports 64 Hz and 25 Hz only")
    if fs == 25:
        bvp = resample_poly(bvp, 25, 64)
    xs, ys, starts = [], [], []
    excluded = {"invalid_label": 0, "invalid_ppg": 0}
    sample_count = fs * WINDOW_SECONDS
    for start in range(0, len(bvp) - sample_count + 1, fs * STEP_SECONDS):
        start_s = start / fs
        y = aggregate_label(labels, start_s, start_s + WINDOW_SECONDS)
        if y is None:
            excluded["invalid_label"] += 1
            continue
        x = preprocess_window(bvp[start:start + sample_count], fs=fs)
        if x is None:
            excluded["invalid_ppg"] += 1
            continue
        xs.append(x)
        ys.append(y)
        starts.append(start_s)
    if not xs:
        raise ValueError(f"{member}: no eligible labeled windows")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, x=np.stack(xs), y=np.asarray(ys, np.float32),
             start_s=np.asarray(starts, np.float64), fs=np.int32(fs),
             subject_id=output.stem, preprocessing_version=PREPROCESSING_VERSION,
             archive_sha256=archive_sha256 or sha256_file(archive))
    return {"subject": output.stem, "windows": len(xs), "duration_s": duration,
            "label_count": len(labels), "fs": fs, "cache": str(output.resolve()),
            "excluded": excluded, "preprocessing_version": PREPROCESSING_VERSION}


def load_subject(path: Path, expected_fs: int = FS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if ("preprocessing_version" not in data or
                str(data["preprocessing_version"].item()) != PREPROCESSING_VERSION or
                "subject_id" not in data or str(data["subject_id"].item()) != path.stem):
            raise ValueError(f"Unversioned or mismatched subject cache; run prepare --force: {path}")
        if (int(data["fs"]) != expected_fs or data["x"].ndim != 2 or
                data["x"].shape[1] != expected_fs * WINDOW_SECONDS):
            raise ValueError(f"Wrong sampling contract: {path}")
        if (data["x"].ndim != 2 or data["y"].shape != (len(data["x"]),) or
                data["start_s"].shape != data["y"].shape or not len(data["x"]) or
                not np.isfinite(data["x"]).all() or not np.isfinite(data["y"]).all() or
                not np.isfinite(data["start_s"]).all() or
                np.any(np.diff(data["start_s"]) <= 0) or np.any(data["start_s"] < 0) or
                np.any((data["y"] < 40) | (data["y"] > 220)) or
                "archive_sha256" not in data or len(str(data["archive_sha256"].item())) != 64):
            raise ValueError(f"Invalid cached windows/labels/timestamps: {path}")
        return data["x"], data["y"], data["start_s"]
