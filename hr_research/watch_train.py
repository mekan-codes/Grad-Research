"""Participant-disjoint evaluation on accepted 25 Hz watch/ECG sessions."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .artifact import detector_probabilities, load_external_detector
from .model import spectral_baseline
from .run import calibrate, cleaned_predictions, device_for, fit_hr, metrics, predict


def load_prepared(root: Path) -> dict[str, dict]:
    grouped: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    paths = sorted(root.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No prepared session NPZ files under {root}")
    seen_sessions = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            fs = int(data["fs"].item())
            subject = str(data["subject_id"].item())
            session = str(data["session_id"].item())
            x = np.asarray(data["x"], np.float32)
            y = np.asarray(data["y"], np.float32)
            activity = np.asarray(data["activity"], str)
        if fs != 25 or x.ndim != 2 or x.shape[1] != 750 or len(x) != len(y):
            raise ValueError(f"{path}: expected 25 Hz, 750-sample labeled windows")
        if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{path}: missing or nonfinite windows/labels")
        if len(activity) != len(y) or not subject or not session:
            raise ValueError(f"{path}: missing subject/session/activity provenance")
        if session in seen_sessions:
            raise ValueError(f"Session {session} appears more than once")
        seen_sessions.add(session)
        grouped[subject]["x"].append(x)
        grouped[subject]["y"].append(y)
        grouped[subject]["activity"].extend(activity.tolist())
        grouped[subject]["session"].extend([session] * len(y))
    return {subject: {"x": np.concatenate(items["x"]),
                      "y": np.concatenate(items["y"]),
                      "activity": items["activity"], "session": items["session"]}
            for subject, items in grouped.items()}


def concatenate(data: dict[str, dict], subjects: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return (np.concatenate([data[s]["x"] for s in subjects]),
            np.concatenate([data[s]["y"] for s in subjects]))


def main() -> None:
    p = argparse.ArgumentParser(description="25 Hz custom-data LOSO with the original HR model")
    p.add_argument("prepared_dir", type=Path)
    p.add_argument("--output", type=Path,
                   default=Path(__file__).resolve().parents[1] / "runs" / time.strftime("watch_%Y%m%d_%H%M%S"))
    p.add_argument("--init-checkpoint", type=Path,
                   help="Optional 25 Hz PPG-DaLiA checkpoint; public data only")
    p.add_argument("--tinyppg-model-file", type=Path,
                   help="External cited TinyPPG model.py, paired with --tinyppg-checkpoint")
    p.add_argument("--tinyppg-checkpoint", type=Path,
                   help="Frozen 25 Hz TinyPPG checkpoint, evaluated on watch people")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        p.error("epochs, patience, and batch size must be positive")
    if bool(args.tinyppg_model_file) != bool(args.tinyppg_checkpoint):
        p.error("Supply both TinyPPG model source and checkpoint, or neither")
    args.fs = 25
    args.dataset = "galaxy_watch_polar"
    records = load_prepared(args.prepared_dir)
    subjects = sorted(records)
    if len(subjects) < 3:
        raise ValueError("Participant-disjoint watch evaluation needs at least three people: train, validation, test")
    device = device_for(args.device)
    detector = None
    if args.tinyppg_checkpoint:
        detector = load_external_detector(args.tinyppg_checkpoint, args.tinyppg_model_file,
                                          fs=25, device=device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    summaries = []
    for i, test_subject in enumerate(subjects):
        val_subject = subjects[(i+1) % len(subjects)]
        train_subjects = [s for s in subjects if s not in (test_subject, val_subject)]
        x_train, y_train = concatenate(records, train_subjects)
        x_val, y_val = concatenate(records, [val_subject])
        x_test, y_test = concatenate(records, [test_subject])
        fold = args.output / f"fold_{test_subject}"
        fold.mkdir()
        model, history = fit_hr(x_train, y_train, x_val, y_val, args, device,
                                fold / "hr_best.pt", args.init_checkpoint)
        (fold / "history.json").write_text(json.dumps(history, indent=2))
        predicted = predict(model, x_test, args.batch_size, device)
        spectral = np.asarray([spectral_baseline(x, fs=25) for x in x_test])
        activities = records[test_subject]["activity"]
        session_ids = records[test_subject]["session"]
        rows = [{"subject": test_subject, "session": session_ids[j],
                 "activity": activities[j], "target_bpm": float(y),
                 "model_bpm": float(pred), "spectral_bpm": float(spec)}
                for j, (y, pred, spec) in enumerate(zip(y_test, predicted, spectral))]
        activity_metrics = {}
        for activity in sorted(set(activities)):
            select = np.asarray(activities) == activity
            activity_metrics[activity] = metrics(y_test[select], predicted[select])
        result = {"test_subject": test_subject, "val_subject": val_subject,
                  "train_subjects": train_subjects, "train_windows": len(x_train),
                  "test_windows": len(x_test), "model": metrics(y_test, predicted),
                  "spectral_comparator": metrics(y_test, spectral),
                  "activity_metrics": activity_metrics,
                  "ecg_reference_requires_trace_review": True}
        if detector is not None:
            calibration = calibrate(model, detector, x_val, y_val, args.batch_size,
                                    device, fs=25)
            (fold / "artifact_calibration.json").write_text(json.dumps(calibration, indent=2))
            chosen = calibration["selected"]
            probabilities = detector_probabilities(detector, x_test, device, args.batch_size)
            cleaned = cleaned_predictions(model, x_test, probabilities,
                                          chosen["threshold"], chosen["min_clean_seconds"],
                                          device, fs=25)
            accepted = np.isfinite(cleaned)
            result["tinyppg"] = {
                "coverage": float(np.mean(accepted)), "accepted": int(accepted.sum()),
                "raw_on_accepted": metrics(y_test[accepted], predicted[accepted]),
                "cleaned_on_accepted": metrics(y_test[accepted], cleaned[accepted]),
                "calibration": chosen,
                "checkpoint": str(args.tinyppg_checkpoint),
                "external_training_subjects_unverified": True,
            }
            for row, value, keep in zip(rows, cleaned, accepted):
                row["tinyppg_accepted"] = bool(keep)
                row["tinyppg_cleaned_bpm"] = float(value) if keep else ""
        with (fold / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (fold / "metrics.json").write_text(json.dumps(result, indent=2))
        summaries.append(result)
        print(f"{test_subject}: {result['model']}", flush=True)
    summary = {"folds": summaries,
               "subject_mean_mae": float(np.mean([r["model"]["mae"] for r in summaries])),
               "note": "Local watch/Polar sample; ECG candidate peaks require trace review"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
