"""Separate 25 Hz watch study: external public-model assessment or local fine-tuning.

This runner evaluates the raw CNN only. No unproven historical TinyPPG weights
are loaded. Artifact-aware watch evaluation needs a separately validated 25 Hz detector.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from .model import spectral_baseline
from .training import (device_for, fit_hr, load_hr_checkpoint, metrics, predict,
                       seed_everything, sha256_file, write_json)
from .run import macro_metrics


def load_prepared(root: Path) -> dict[str, dict]:
    grouped = defaultdict(lambda: defaultdict(list))
    paths = sorted(root.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No prepared watch/ECG sessions under {root}")
    seen_sessions = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            fs = int(data["fs"].item())
            subject = str(data["subject_id"].item())
            session = str(data["session_id"].item())
            x, y = np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32)
            activity = np.asarray(data["activity"], str)
        if fs != 25 or x.ndim != 2 or x.shape[1] != 750 or y.shape != (len(x),):
            raise ValueError(f"{path}: expected 25 Hz, 750-sample labeled windows")
        if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{path}: missing or nonfinite windows/labels")
        if len(activity) != len(y) or not subject or not session:
            raise ValueError(f"{path}: missing subject/session/activity provenance")
        if session in seen_sessions:
            raise ValueError(f"Duplicate session: {session}")
        seen_sessions.add(session)
        grouped[subject]["x"].append(x)
        grouped[subject]["y"].append(y)
        grouped[subject]["activity"].extend(activity.tolist())
        grouped[subject]["session"].extend([session] * len(y))
    return {subject: {"x": np.concatenate(items["x"]), "y": np.concatenate(items["y"]),
                      "activity": items["activity"], "session": items["session"]}
            for subject, items in grouped.items()}


def concatenate(records, subjects):
    return np.concatenate([records[s]["x"] for s in subjects]), np.concatenate([records[s]["y"] for s in subjects])


def main() -> None:
    p = argparse.ArgumentParser(description="Separate raw-CNN watch/ECG study")
    p.add_argument("prepared_dir", type=Path)
    p.add_argument("--mode", choices=("external", "fine-tune"), default="external")
    p.add_argument("--init-checkpoint", type=Path, help="New-architecture 25 Hz public HR checkpoint")
    p.add_argument("--output", type=Path,
                   default=Path(__file__).resolve().parents[1] / "runs" / time.strftime("watch_%Y%m%d_%H%M%S"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) <= 0 or args.lr <= 0:
        p.error("Training settings must be positive")
    if args.mode == "external" and args.init_checkpoint is None:
        p.error("External evaluation requires --init-checkpoint; local training is a separate --mode fine-tune study")
    args.fs, args.dataset = 25, "galaxy_watch_polar"
    records = load_prepared(args.prepared_dir)
    subjects = sorted(records)
    if args.mode == "fine-tune" and len(subjects) < 3:
        raise ValueError("Fine-tuning needs at least three distinct people for train/validation/test")
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    seed_everything(args.seed)
    external_model = load_hr_checkpoint(args.init_checkpoint, 25, device, public_only=True) if args.mode == "external" else None
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {**vars(args), "prepared_sha256": {
        path.name: sha256_file(path) for path in sorted(args.prepared_dir.glob("*.npz"))},
        "initial_checkpoint_sha256": sha256_file(args.init_checkpoint) if args.init_checkpoint else None})
    results = []
    for index, subject in enumerate(subjects):
        fold = args.output / f"subject_{subject}"
        fold.mkdir()
        model = external_model
        provenance = {"mode": args.mode, "test_subject": subject}
        if args.mode == "fine-tune":
            validation = subjects[(index + 1) % len(subjects)]
            training = [s for s in subjects if s not in (subject, validation)]
            x_train, y_train = concatenate(records, training)
            x_val, y_val = concatenate(records, [validation])
            provenance.update({"train_subjects": training, "validation_subject": validation})
            model, history = fit_hr(x_train, y_train, x_val, y_val, args, device,
                                    fold / "hr_best.pt", args.init_checkpoint, provenance)
            write_json(fold / "hr_history.json", history)
        x, y = records[subject]["x"], records[subject]["y"]
        predicted = predict(model, x, args.batch_size, device)
        spectral = np.asarray([spectral_baseline(window, 25) for window in x])
        activities = np.asarray(records[subject]["activity"])
        result = {**provenance, "raw": metrics(y, predicted),
                  "spectral_comparator": metrics(y, spectral),
                  "activity_metrics": {a: metrics(y[activities == a], predicted[activities == a])
                                       for a in sorted(set(activities))},
                  "ecg_reference_requires_trace_review": True, "artifact_framework_evaluated": False}
        rows = [{"subject": subject, "session": records[subject]["session"][i],
                 "activity": str(activities[i]), "target_bpm": float(target),
                 "raw_bpm": float(estimate), "spectral_bpm": float(comparator)}
                for i, (target, estimate, comparator) in enumerate(zip(y, predicted, spectral))]
        with (fold / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        write_json(fold / "metrics.json", result)
        results.append(result)
        write_json(args.output / "summary.json", {"mode": args.mode, "raw": macro_metrics(results, "raw"),
                   "subjects": results, "ecg_reference_requires_trace_review": True,
                   "note": "Watch results are separate from public LOSO; candidate ECG peaks need trace review"})
        print(f"{subject}: {result['raw']}", flush=True)


if __name__ == "__main__":
    main()
