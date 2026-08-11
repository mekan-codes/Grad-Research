from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt


DEFAULT_SESSION_DIR = (
    Path(__file__).resolve().parent
    / "data-set-mekan"
    / "session_20260701_152619_test_15"
)

PLOTS = [
    {
        "title": "ECG",
        "filename": "polar_ecg.csv",
        "output_filename": "polar_ecg_filtered.csv",
        "columns": ["ecg_uv"],
        "ylabel": "ECG (uV)",
        "sample_rate_key": "polar_ecg_hz",
        "low_hz": 0.5,
        "high_hz": 4.0,
        "use_filter": False,
        "invert_polarity": True,
    },
    {
        "title": "PPG",
        "filename": "watch_ppg.csv",
        "output_filename": "watch_ppg_filtered.csv",
        "columns": ["ppg_green", "ppg_red", "ppg_ir"],
        "ylabel": "Filtered PPG value",
        "sample_rate_key": "watch_ppg_hz",
        "low_hz": 0.5,
        "high_hz": 4.0,
    },
    {
        "title": "IMU",
        "filename": "watch_imu.csv",
        "output_filename": "watch_imu_filtered.csv",
        "columns": ["acc_x", "acc_y", "acc_z"],
        "ylabel": "Filtered acceleration",
        "sample_rate_key": "watch_imu_hz",
        "low_hz": 0.5,
        "high_hz": 10.0,
    },
]


def parse_number(value: str | None) -> float | None:
    if value is None or value == "":
        return None

    try:
        number = float(value)
    except ValueError:
        return None

    if not math.isfinite(number):
        return None
    return number


def load_metadata(session_dir: Path) -> dict:
    metadata_path = session_dir / "metadata.json"
    if not metadata_path.exists():
        return {}

    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        return json.load(metadata_file)


def load_session_start_ms(metadata: dict) -> float | None:
    return parse_number(metadata.get("start_time_unix_ms"))


def read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = list(reader.fieldnames or [])
        return fieldnames, list(reader)


def make_time_seconds(
    rows: list[dict[str, str]],
    session_start_ms: float | None,
) -> list[float | None]:
    first_timestamp_ms = session_start_ms
    if first_timestamp_ms is None:
        for row in rows:
            timestamp_ms = parse_number(row.get("timestamp_unix_ms"))
            if timestamp_ms is not None:
                first_timestamp_ms = timestamp_ms
                break

    if first_timestamp_ms is None:
        return [None] * len(rows)

    time_seconds = []
    for row in rows:
        timestamp_ms = parse_number(row.get("timestamp_unix_ms"))
        if timestamp_ms is None:
            time_seconds.append(None)
        else:
            time_seconds.append((timestamp_ms - first_timestamp_ms) / 1000.0)
    return time_seconds


def estimate_sample_rate_hz(rows: list[dict[str, str]]) -> float | None:
    timestamps_ms = [
        timestamp_ms
        for row in rows
        if (timestamp_ms := parse_number(row.get("timestamp_unix_ms"))) is not None
    ]
    if len(timestamps_ms) < 2:
        return None

    diffs_seconds = np.diff(timestamps_ms) / 1000.0
    diffs_seconds = diffs_seconds[diffs_seconds > 0]
    if len(diffs_seconds) == 0:
        return None

    return 1.0 / float(np.median(diffs_seconds))


def resolve_sample_rate_hz(
    rows: list[dict[str, str]],
    metadata: dict,
    sample_rate_key: str,
) -> float:
    sample_rate_hz = parse_number(metadata.get(sample_rate_key))
    if sample_rate_hz is not None and sample_rate_hz > 0:
        return sample_rate_hz

    estimated_sample_rate_hz = estimate_sample_rate_hz(rows)
    if estimated_sample_rate_hz is None:
        raise ValueError("Could not resolve sample rate from metadata or timestamps")
    return estimated_sample_rate_hz


def bandpass_filter(
    values: np.ndarray,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    nyquist_hz = sample_rate_hz / 2.0
    if low_hz <= 0:
        raise ValueError(f"Low cutoff must be positive, got {low_hz}")
    if high_hz >= nyquist_hz:
        raise ValueError(
            f"High cutoff {high_hz} Hz must be below Nyquist {nyquist_hz:.3f} Hz"
        )

    sos = butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate_hz,
        output="sos",
    )

    default_padlen = 3 * (2 * len(sos) + 1)
    if len(values) > default_padlen:
        return sosfiltfilt(sos, values)
    return sosfilt(sos, values)


def filter_column(
    rows: list[dict[str, str]],
    column: str,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
) -> list[float | None]:
    raw_values = [parse_number(row.get(column)) for row in rows]
    valid_indices = np.array(
        [index for index, value in enumerate(raw_values) if value is not None],
        dtype=float,
    )
    valid_values = np.array(
        [value for value in raw_values if value is not None],
        dtype=float,
    )
    filtered_values: list[float | None] = [None] * len(rows)

    if len(valid_values) < 2:
        return filtered_values

    sample_indices = np.arange(len(rows), dtype=float)
    filled_values = np.interp(sample_indices, valid_indices, valid_values)
    filtered = bandpass_filter(filled_values, sample_rate_hz, low_hz, high_hz)

    valid_index_set = set(valid_indices.astype(int).tolist())
    for index, value in enumerate(filtered):
        if index in valid_index_set:
            filtered_values[index] = float(value)
    return filtered_values


def format_filtered_value(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.10g}"


def save_filtered_csv(
    output_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
    filtered_series: dict[str, list[float | None]],
) -> list[str]:
    filtered_fieldnames = [f"{column}_filtered" for column in filtered_series]
    output_fieldnames = list(fieldnames)
    for fieldname in filtered_fieldnames:
        if fieldname not in output_fieldnames:
            output_fieldnames.append(fieldname)

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=output_fieldnames)
        writer.writeheader()
        for row_index, row in enumerate(rows):
            output_row = dict(row)
            for column, values in filtered_series.items():
                output_row[f"{column}_filtered"] = format_filtered_value(
                    values[row_index]
                )
            writer.writerow(output_row)

    return filtered_fieldnames


def load_raw_series(
    rows: list[dict[str, str]],
    columns: list[str],
) -> dict[str, list[float | None]]:
    series = {}
    for column in columns:
        values = [parse_number(row.get(column)) for row in rows]
        if any(value is not None for value in values):
            series[column] = values
    return series


def invert_series_for_plot(
    series: dict[str, list[float | None]],
) -> dict[str, list[float | None]]:
    return {
        column: [None if value is None else -value for value in values]
        for column, values in series.items()
    }


def draw_series(
    ax: plt.Axes,
    rows: list[dict[str, str]],
    series: dict[str, list[float | None]],
    session_start_ms: float | None,
    title: str,
    ylabel: str,
    show_xlabel: bool,
) -> None:
    time_seconds = make_time_seconds(rows, session_start_ms)
    for column, values in series.items():
        x_values = []
        y_values = []
        for time_value, signal_value in zip(time_seconds, values):
            if time_value is None or signal_value is None:
                continue
            x_values.append(time_value)
            y_values.append(signal_value)
        ax.plot(x_values, y_values, linewidth=1.0, label=column)

    ax.set_title(title)
    if show_xlabel:
        ax.set_xlabel("Time (seconds from session start)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if len(series) > 1:
        ax.legend(loc="best")


def plot_file(
    ax: plt.Axes,
    session_dir: Path,
    filename: str,
    output_filename: str,
    title: str,
    columns: list[str],
    ylabel: str,
    sample_rate_key: str,
    low_hz: float,
    high_hz: float,
    session_start_ms: float | None,
    metadata: dict,
    use_filter: bool = True,
    invert_polarity: bool = False,
    show_xlabel: bool = True,
) -> None:
    csv_path = session_dir / filename
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing expected file: {csv_path}")

    fieldnames, rows = read_csv_rows(csv_path)
    if not use_filter:
        raw_series = load_raw_series(rows, columns)
        if not raw_series:
            raise ValueError(f"No numeric data found in {csv_path}")

        plot_series = invert_series_for_plot(raw_series) if invert_polarity else raw_series
        draw_series(
            ax=ax,
            rows=rows,
            series=plot_series,
            session_start_ms=session_start_ms,
            title=f"{title} - {session_dir.name}",
            ylabel=ylabel,
            show_xlabel=show_xlabel,
        )
        polarity_note = " (polarity inverted for display)" if invert_polarity else ""
        print(f"Plotted raw {title}: {', '.join(raw_series.keys())}{polarity_note}")
        return

    sample_rate_hz = resolve_sample_rate_hz(rows, metadata, sample_rate_key)
    filtered_series = {}
    for column in columns:
        values = filter_column(rows, column, sample_rate_hz, low_hz, high_hz)
        if any(value is not None for value in values):
            filtered_series[column] = values

    if not filtered_series:
        raise ValueError(f"No numeric data found in {csv_path}")

    output_path = session_dir / output_filename
    filtered_columns = save_filtered_csv(output_path, fieldnames, rows, filtered_series)

    plot_series = (
        invert_series_for_plot(filtered_series) if invert_polarity else filtered_series
    )
    draw_series(
        ax=ax,
        rows=rows,
        series=plot_series,
        session_start_ms=session_start_ms,
        title=f"{title} {low_hz:g}-{high_hz:g} Hz band-pass - {session_dir.name}",
        ylabel=ylabel,
        show_xlabel=show_xlabel,
    )
    print(
        f"Saved {output_path.name} with {', '.join(filtered_columns)} "
        f"(fs={sample_rate_hz:g} Hz)"
    )
    print(f"Plotted filtered {title}: {', '.join(filtered_series.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Band-pass filter and plot ECG, PPG, and IMU in one window."
    )
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=DEFAULT_SESSION_DIR,
        help=f"Session directory to plot. Default: {DEFAULT_SESSION_DIR}",
    )
    args = parser.parse_args()

    session_dir = args.session_dir.resolve()
    if not session_dir.exists():
        raise FileNotFoundError(f"Session directory does not exist: {session_dir}")

    metadata = load_metadata(session_dir)
    session_start_ms = load_session_start_ms(metadata)

    fig, axes = plt.subplots(
        len(PLOTS),
        1,
        figsize=(14, 9),
        sharex=True,
        num=f"Session graphs - {session_dir.name}",
    )
    fig.suptitle(session_dir.name)

    for index, (plot_spec, ax) in enumerate(zip(PLOTS, axes)):
        plot_file(
            ax=ax,
            session_dir=session_dir,
            session_start_ms=session_start_ms,
            metadata=metadata,
            show_xlabel=index == len(PLOTS) - 1,
            **plot_spec,
        )

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
