"""Separate 25 Hz Galaxy Watch / Polar H10 research-data path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from .data import WINDOW_SECONDS, preprocess_window

WATCH_FS = 25
ECG_FS = 130
REQUIRED_FILES = ("metadata.json", "watch_ppg.csv", "watch_imu.csv",
                  "polar_ecg.csv")


def read_events(session: Path) -> pd.DataFrame:
    """Activity annotations are optional context, never HR supervision."""
    try:
        return pd.read_csv(session / "events.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=["timestamp_ns", "event_type", "event_value"])


def stream(path: Path, value_columns: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    required = ("timestamp_ns",) + value_columns
    if not set(required) <= set(frame.columns):
        raise ValueError(f"{path}: required columns {required}")
    frame = frame.loc[:, required].apply(pd.to_numeric, errors="coerce").dropna()
    if frame.empty:
        return np.empty(0, np.int64), np.empty((0, len(value_columns)), np.float64)
    timestamps = frame["timestamp_ns"].to_numpy(dtype=np.int64)
    values = frame[list(value_columns)].to_numpy(dtype=np.float64)
    return timestamps, values


def stream_stats(timestamps: np.ndarray) -> dict:
    if len(timestamps) < 2:
        return {"samples": len(timestamps), "rate_hz": None, "max_gap_s": None,
                "monotonic": True, "duration_s": 0.0}
    gaps = np.diff(timestamps) / 1e9
    positive = gaps[gaps > 0]
    return {"samples": len(timestamps),
            "rate_hz": float(1 / np.median(positive)) if len(positive) else None,
            "max_gap_s": float(np.max(gaps)),
            "monotonic": bool(np.all(gaps > 0)),
            "duration_s": float((timestamps[-1]-timestamps[0])/1e9)}


def audit_session(session: Path) -> dict:
    reasons = []
    missing = [name for name in REQUIRED_FILES if not (session / name).is_file()]
    if missing:
        return {"session": session.name, "ready": False,
                "reasons": [f"Missing {name}" for name in missing]}
    metadata = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    ppg_t, ppg = stream(session / "watch_ppg.csv", ("ppg_green",))
    valid_ppg = ppg[:, 0] != 0
    signal_t = ppg_t[valid_ppg]
    imu_t, _ = stream(session / "watch_imu.csv", ("accel_x", "accel_y", "accel_z"))
    ecg_t, _ = stream(session / "polar_ecg.csv", ("ecg_uv",))
    streams = {"ppg": stream_stats(signal_t), "imu": stream_stats(imu_t),
               "ecg": stream_stats(ecg_t)}
    if metadata.get("ppg_channel") != "green":
        reasons.append("Metadata does not confirm the green PPG channel")
    if metadata.get("ecg_unit") != "microvolts":
        reasons.append("ECG units are not confirmed as microvolts")
    for name in streams:
        if streams[name]["samples"] == 0:
            reasons.append(f"No {name.upper()} samples")
        if not streams[name]["monotonic"]:
            reasons.append(f"{name.upper()} timestamps are not strictly increasing")
        if streams[name]["max_gap_s"] is not None and streams[name]["max_gap_s"] > 1:
            reasons.append(f"{name.upper()} has a gap longer than 1 second")
    ppg_nonzero_fraction = float(np.mean(valid_ppg)) if ppg.size else 0.0
    if signal_t.size and np.ptp(ppg[valid_ppg, 0]) < 1e-8:
        reasons.append("PPG is flat")
    if ppg.size and ppg_nonzero_fraction < 0.5:
        reasons.append("PPG is mostly zero")
    for name, low, high in (("ppg", 20, 30), ("imu", 20, 30), ("ecg", 120, 140)):
        rate = streams[name]["rate_hz"]
        if rate is not None and not low <= rate <= high:
            reasons.append(f"{name.upper()} effective rate {rate:.2f} Hz is outside {low}-{high}")
    overlap = 0.0
    if len(signal_t) and len(imu_t) and len(ecg_t):
        overlap = max(0., (min(signal_t[-1], imu_t[-1], ecg_t[-1]) -
                           max(signal_t[0], imu_t[0], ecg_t[0])) / 1e9)
    if overlap < WINDOW_SECONDS:
        reasons.append("Less than one 30-second interval overlaps across all streams")
    events = read_events(session)
    event_column = "event_type" if "event_type" in events else "event"
    activity_markers_present = bool(not events.empty and event_column in events
        and events[event_column].astype(str).str.contains(
            "activity|marker|rest|walk|reading|typing|standing|recovery", case=False).any())
    return {"session": session.name, "ready": not reasons, "reasons": reasons,
            "streams": streams, "ppg_raw_samples": len(ppg_t),
            "ppg_nonzero_fraction": ppg_nonzero_fraction,
            "overlap_s": overlap,
            "event_count": len(events), "activity_markers_present": activity_markers_present,
            "warnings": [] if activity_markers_present else [
                "No usable activity markers; HR preparation is allowed and activity remains UNKNOWN"]}


def detect_r_peaks(timestamps: np.ndarray, ecg_uv: np.ndarray) -> tuple[np.ndarray, dict]:
    """Candidate R peaks; outputs require ECG trace review before final claims."""
    if len(ecg_uv) < ECG_FS * WINDOW_SECONDS:
        raise ValueError("ECG is shorter than a 30-second reference interval")
    filtered = sosfiltfilt(butter(2, (5, 25), btype="bandpass", fs=ECG_FS,
                                 output="sos"), ecg_uv)
    candidates = []
    for polarity in (1, -1):
        wave = filtered * polarity
        spread = np.median(np.abs(wave - np.median(wave)))
        peaks, _ = find_peaks(wave, distance=int(0.3 * ECG_FS),
                              prominence=max(2.5 * spread, 10.0))
        intervals = np.diff(timestamps[peaks]) / 1e9
        plausible = intervals[(intervals >= 0.3) & (intervals <= 1.5)]
        score = len(plausible) / max(len(intervals), 1)
        candidates.append((score, len(plausible), polarity, peaks))
    _, count, polarity, peaks = max(candidates, key=lambda c: (c[0], c[1]))
    if count < 10:
        raise ValueError("Too few plausible R-R intervals for ECG-derived labels")
    return timestamps[peaks], {"peak_count": len(peaks), "plausible_intervals": count,
                                "selected_polarity": polarity,
                                "method": "5-25Hz filter, adaptive prominence, 0.3s refractory"}


def reference_hr(r_peaks_ns: np.ndarray, start_ns: int, stop_ns: int) -> float | None:
    rr = np.diff(r_peaks_ns) / 1e9
    midpoints = r_peaks_ns[:-1] + np.diff(r_peaks_ns)//2
    eligible = (midpoints >= start_ns) & (midpoints < stop_ns) & (rr >= 0.3) & (rr <= 1.5)
    if eligible.sum() < 10:
        return None
    intervals = rr[eligible]
    if np.std(intervals) / np.mean(intervals) > 0.35:
        return None
    return float(np.median(60.0 / intervals))


def activity_at(events: pd.DataFrame, start_ns: int) -> str:
    kind = "event_type" if "event_type" in events else "event"
    value = "event_value" if "event_value" in events else "label"
    if not {"timestamp_ns", kind, value} <= set(events.columns):
        return "UNKNOWN"
    times = pd.to_numeric(events["timestamp_ns"], errors="coerce")
    prior = events[times <= start_ns]
    marked = prior[prior[kind].astype(str).str.contains(
        "activity|marker|rest|walk|reading|typing|standing|recovery", case=False)]
    if marked.empty:
        return "UNKNOWN"
    return str(marked.iloc[-1][value])


def prepare_session(session: Path, subject_id: str, output: Path) -> dict:
    audit = audit_session(session)
    if not audit["ready"]:
        raise ValueError(f"Session failed data gate: {audit['reasons']}")
    ppg_t, ppg = stream(session / "watch_ppg.csv", ("ppg_green",))
    ecg_t, ecg = stream(session / "polar_ecg.csv", ("ecg_uv",))
    events = read_events(session)
    peaks, peak_report = detect_r_peaks(ecg_t, ecg[:, 0])
    starts = np.arange(max(ppg_t[0], ecg_t[0]),
                       min(ppg_t[-1], ecg_t[-1]) - WINDOW_SECONDS*1_000_000_000 + 1,
                       15*1_000_000_000, dtype=np.int64)
    windows, labels, accepted_starts, activities = [], [], [], []
    for start in starts:
        stop = int(start + WINDOW_SECONDS*1_000_000_000)
        left, right = np.searchsorted(ppg_t, (start, stop))
        times = ppg_t[left:right]
        values = ppg[left:right, 0]
        if len(times) < WATCH_FS * 25 or np.diff(times).max(initial=0) > 200_000_000:
            continue
        # A tracker can emit zero ADC samples while the optical sensor warms up.
        # Never interpolate those samples into a training window.
        if np.any(values == 0):
            continue
        ecg_left, ecg_right = np.searchsorted(ecg_t, (start, stop))
        ecg_window_t = ecg_t[ecg_left:ecg_right]
        if len(ecg_window_t) < ECG_FS * 25 or np.diff(ecg_window_t).max(initial=0) > 100_000_000:
            continue
        grid = start + np.arange(WATCH_FS*WINDOW_SECONDS, dtype=np.int64) * 40_000_000
        if times[0] - start > 100_000_000 or stop - times[-1] > 100_000_000:
            continue
        signal = preprocess_window(np.interp(grid, times, values), fs=WATCH_FS)
        label = reference_hr(peaks, int(start), stop)
        if signal is None or label is None:
            continue
        windows.append(signal)
        labels.append(label)
        accepted_starts.append(start)
        activities.append(activity_at(events, int(start)))
    if not windows:
        raise ValueError("No windows passed PPG continuity and ECG label checks")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, x=np.stack(windows), y=np.asarray(labels, np.float32),
             start_ns=np.asarray(accepted_starts, np.int64), fs=np.int32(WATCH_FS),
             subject_id=subject_id, session_id=session.name,
             activity=np.asarray(activities))
    return {"session": session.name, "subject_id": subject_id,
            "windows": len(windows), "output": str(output), "audit": audit,
            "ecg_peak_report": peak_report,
            "ecg_reference_requires_trace_review": True}


def main() -> None:
    p = argparse.ArgumentParser(description="Audit or prepare a 25 Hz watch/Polar session")
    p.add_argument("command", choices=("audit", "prepare"))
    p.add_argument("session", type=Path)
    p.add_argument("--subject-id", help="Stable coded person ID; required for prepare")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.command == "audit":
        print(json.dumps(audit_session(args.session), indent=2))
        return
    if not args.subject_id or not args.output:
        p.error("prepare requires --subject-id and --output")
    print(json.dumps(prepare_session(args.session, args.subject_id, args.output), indent=2))


if __name__ == "__main__":
    main()
