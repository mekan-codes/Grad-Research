from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


GRAD_ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = GRAD_ROOT / "HEART-RATE-ESTIMATION-MODEL"
if str(HR_ROOT) not in sys.path:
    sys.path.insert(0, str(HR_ROOT))

from scripts.prepare_collector_session import build_prepared_frame, validate_prepared  # noqa: E402
from scripts.prepare_ppg_dalia import prepare_one_pickle  # noqa: E402
from src.data.resampling import anti_alias_resample_uniform, interpolate_to_grid  # noqa: E402


# Edit these values, then press Run. No path typing is needed.
ASK_IN_TERMINAL = False

# Options: "auto", "collector_sessions", "prepared_csvs", "ppg_dalia_raw"
DATASET_KIND = "auto"

# Examples:
# INPUT_PATH = GRAD_ROOT / "datasets" / "mekan_data"
# INPUT_PATH = GRAD_ROOT / "datasets" / "ppg_dalia_raw"
# INPUT_PATH = HR_ROOT / "data" / "input" / "prepared"
INPUT_PATH = GRAD_ROOT / "datasets" / "mekan_data"

# Set to None to let the script choose a clean default from DATASET_KIND.
OUTPUT_CSV_DIR: Path | None = None

TARGET_HZ = 25.0
OVERWRITE = True

# For collector sessions: use one subject id per person, not per short recording.
# Exact session-folder names can be mapped here.
# Example:
# SESSION_SUBJECT_MAP = {
#     "session_20260701_152619_test_15": "S1",
#     "session_20260703_101500_friend": "S2",
# }
SESSION_SUBJECT_MAP: dict[str, str] = {}
DEFAULT_SUBJECT_ID = "S1"


def main() -> int:
    input_path = ask_path("Dataset/session folder to preprocess", INPUT_PATH)
    dataset_kind = detect_dataset_kind(input_path) if DATASET_KIND == "auto" else DATASET_KIND
    output_dir = OUTPUT_CSV_DIR or default_output_dir(dataset_kind)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Preprocessing kind: {dataset_kind}", flush=True)
    print(f"Input: {input_path}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print(f"Target frequency: {TARGET_HZ:g} Hz", flush=True)

    if dataset_kind == "collector_sessions":
        summary = preprocess_collector_sessions(input_path, output_dir)
    elif dataset_kind == "prepared_csvs":
        summary = preprocess_prepared_csvs(input_path, output_dir)
    elif dataset_kind == "ppg_dalia_raw":
        summary = preprocess_ppg_dalia_raw(input_path, output_dir)
    else:
        raise ValueError(f"Unknown DATASET_KIND: {dataset_kind}")

    summary.update(
        {
            "dataset_kind": dataset_kind,
            "input_path": str(input_path),
            "output_csv_dir": str(output_dir),
            "target_hz": float(TARGET_HZ),
        }
    )
    manifest_path = output_dir.parent / "preprocess_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone. Training-ready 25 Hz subject CSVs are here:\n{output_dir}", flush=True)
    print(f"Manifest:\n{manifest_path}", flush=True)
    return 0


def preprocess_collector_sessions(root: Path, output_dir: Path) -> dict[str, Any]:
    sessions = discover_collector_sessions(root)
    if not sessions:
        raise FileNotFoundError(f"No collector sessions with watch_ppg.csv found under {root}")

    grouped: dict[str, list[pd.DataFrame]] = defaultdict(list)
    reports: list[dict[str, Any]] = []
    for session in sessions:
        subject = subject_for_session(session)
        print(f"Preparing collector session {session.name} -> {subject}", flush=True)
        frame, report = build_prepared_frame(
            session_dir=session,
            hr_tolerance_ms=2000,
            imu_tolerance_ms=250,
            ecg_tolerance_ms=40,
            target_hz=float(TARGET_HZ),
        )
        validate_prepared(frame, report)
        grouped[subject].append(frame)
        reports.append(report)

    outputs = []
    for subject, frames in sorted(grouped.items(), key=lambda item: subject_sort_key(item[0])):
        combined = concatenate_sessions(frames)
        output_path = output_dir / f"{subject}.csv"
        write_csv(combined, output_path)
        outputs.append({"subject": subject, "path": str(output_path), "rows": int(combined.shape[0])})
        print(f"Wrote {output_path} ({combined.shape[0]} rows)", flush=True)
    return {"subjects": outputs, "session_reports": reports}


def preprocess_prepared_csvs(input_path: Path, output_dir: Path) -> dict[str, Any]:
    paths = discover_csvs(input_path)
    if not paths:
        raise FileNotFoundError(f"No S*.csv files found in {input_path}")

    outputs = []
    for path in paths:
        converted = convert_prepared_csv_to_25hz(path)
        output_path = output_dir / path.name
        write_csv(converted, output_path)
        outputs.append({"subject": path.stem.upper(), "path": str(output_path), "rows": int(converted.shape[0])})
        print(f"{path.name}: {converted.shape[0]} rows -> {output_path}", flush=True)
    return {"subjects": outputs}


def preprocess_ppg_dalia_raw(root: Path, output_dir: Path) -> dict[str, Any]:
    pkl_paths = discover_ppg_dalia_pickles(root)
    if not pkl_paths:
        raise FileNotFoundError(f"No PPG-DaLiA S*.pkl files found under {root}")

    outputs = []
    for path in pkl_paths:
        subject = normalize_subject(path.stem)
        print(f"Preparing PPG-DaLiA {path} -> {subject}.csv", flush=True)
        frame = prepare_one_pickle(path, target_hz=float(TARGET_HZ))
        output_path = output_dir / f"{subject}.csv"
        write_csv(frame, output_path)
        outputs.append({"subject": subject, "path": str(output_path), "rows": int(frame.shape[0])})
    return {"subjects": outputs}


def convert_prepared_csv_to_25hz(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "time" not in frame.columns:
        raise ValueError(f"{path} is missing required column: time")

    ppg_column = first_existing_column(frame, ("ppg", "bvp", "ppg_green", "ppg_ir", "ppg_red"))
    if ppg_column is None:
        raise ValueError(f"{path} is missing a PPG column. Expected one of: ppg, bvp, ppg_green, ppg_ir, ppg_red")

    time = pd.to_numeric(frame["time"], errors="coerce").to_numpy(dtype=float)
    ppg = pd.to_numeric(frame[ppg_column], errors="coerce").to_numpy(dtype=float)
    finite_time = time[np.isfinite(time)]
    if finite_time.size < 3:
        raise ValueError(f"{path} has too few finite timestamps")

    source_hz = estimate_hz(finite_time)
    ppg_25, target_time = anti_alias_resample_uniform(ppg, source_hz=source_hz, target_hz=float(TARGET_HZ))
    source_time = time - float(np.nanmin(finite_time))

    out = pd.DataFrame({"time": target_time, "ppg": ppg_25})
    optional_columns = {
        "hr": ("hr", "hr_bpm", "heart_rate"),
        "acc_x": ("acc_x", "x"),
        "acc_y": ("acc_y", "y"),
        "acc_z": ("acc_z", "z"),
        "ecg": ("ecg", "ecg_uv"),
    }
    for output_column, candidates in optional_columns.items():
        source_column = first_existing_column(frame, candidates)
        if source_column is None:
            out[output_column] = np.nan
            continue
        values = pd.to_numeric(frame[source_column], errors="coerce").to_numpy(dtype=float)
        out[output_column] = interpolate_to_grid(source_time, values, target_time)
    return out[["time", "ppg", "hr", "acc_x", "acc_y", "acc_z", "ecg"]]


def detect_dataset_kind(path: Path) -> str:
    if path.is_file() and path.suffix.lower() == ".csv":
        return "prepared_csvs"
    if path.is_file() and path.suffix.lower() == ".pkl":
        return "ppg_dalia_raw"
    if (path / "watch_ppg.csv").exists() or any(path.rglob("watch_ppg.csv")):
        return "collector_sessions"
    if list(path.glob("S*.csv")):
        return "prepared_csvs"
    if list(path.rglob("S*.pkl")):
        return "ppg_dalia_raw"
    raise ValueError(
        "Could not auto-detect dataset kind. Set DATASET_KIND to "
        "'collector_sessions', 'prepared_csvs', or 'ppg_dalia_raw'."
    )


def default_output_dir(dataset_kind: str) -> Path:
    if dataset_kind == "collector_sessions":
        return GRAD_ROOT / "preprocessing" / "preprocessed_files" / "mekan_25hz" / "csv_subjects"
    if dataset_kind in {"prepared_csvs", "ppg_dalia_raw"}:
        return GRAD_ROOT / "preprocessing" / "preprocessed_files" / "ppg_dalia_25hz" / "csv_subjects"
    return GRAD_ROOT / "preprocessing" / "preprocessed_files" / "custom_25hz" / "csv_subjects"


def discover_collector_sessions(root: Path) -> list[Path]:
    candidates = [root] if (root / "watch_ppg.csv").exists() else []
    candidates.extend(path.parent for path in root.rglob("watch_ppg.csv") if path.parent not in candidates)
    return sorted(candidates)


def discover_csvs(path: Path) -> list[Path]:
    if path.is_file() and path.suffix.lower() == ".csv":
        return [path]
    return sorted(path.glob("S*.csv"), key=subject_sort_key)


def discover_ppg_dalia_pickles(root: Path) -> list[Path]:
    if root.is_file() and root.suffix.lower() == ".pkl":
        return [root]
    return sorted(root.rglob("S*.pkl"), key=subject_sort_key)


def concatenate_sessions(frames: list[pd.DataFrame]) -> pd.DataFrame:
    shifted = []
    offset = 0.0
    for frame in frames:
        current = frame.copy()
        if current.empty:
            continue
        duration = float(current["time"].max() - current["time"].min())
        current["time"] = current["time"] - float(current["time"].min()) + offset
        shifted.append(current)
        offset += duration + 1.0
    if not shifted:
        return pd.DataFrame(columns=["time", "ppg", "hr", "acc_x", "acc_y", "acc_z", "ecg"])
    return pd.concat(shifted, ignore_index=True)


def subject_for_session(session: Path) -> str:
    if session.name in SESSION_SUBJECT_MAP:
        return normalize_subject(SESSION_SUBJECT_MAP[session.name])
    guessed = guess_subject_from_name(session.name)
    return normalize_subject(guessed or DEFAULT_SUBJECT_ID)


def guess_subject_from_name(name: str) -> str | None:
    for token in name.replace("-", "_").split("_"):
        token = token.upper()
        if token.startswith("S") and token[1:].isdigit():
            return token
    return None


def normalize_subject(value: str) -> str:
    subject = str(value).strip().upper().removesuffix(".CSV").removesuffix(".PKL")
    if not subject.startswith("S") and subject.isdigit():
        subject = f"S{subject}"
    if not subject:
        raise ValueError("Subject id cannot be empty")
    return subject


def subject_sort_key(value: str | Path) -> tuple[int, str]:
    stem = Path(value).stem.upper()
    if stem.startswith("S"):
        numeric = stem[1:]
    else:
        numeric = stem
    try:
        return int(numeric), stem
    except ValueError:
        return 9999, stem


def first_existing_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower_map = {column.lower(): column for column in frame.columns}
    for name in names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def estimate_hz(time: np.ndarray) -> float:
    diffs = np.diff(np.asarray(time, dtype=float))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        raise ValueError("Cannot estimate sampling rate from timestamps")
    return float(1.0 / np.median(diffs))


def write_csv(frame: pd.DataFrame, output_path: Path) -> None:
    if output_path.exists() and not OVERWRITE:
        raise FileExistsError(f"Output already exists and OVERWRITE=False: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)


def ask_path(prompt: str, default: Path) -> Path:
    if not ASK_IN_TERMINAL:
        return default
    value = input(f"{prompt}\nDefault: {default}\nPath: ").strip().strip('"')
    return Path(value) if value else default


if __name__ == "__main__":
    raise SystemExit(main())
