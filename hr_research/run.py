from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .artifact import (detector_probabilities, load_detector, longest_clean_crop,
                       train_detector)
from .data import SUBJECTS, archive_subjects, load_subject, prepare_subject
from .model import HeartRateCNN, spectral_baseline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data/cache64"
DEFAULT_RUNS = ROOT / "runs"


def cache_for(fs: int) -> Path:
    return DEFAULT_CACHE if fs == 64 else ROOT / "data/cache25"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strict subject-disjoint 64 Hz PPG-DaLiA experiment")
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Build 64 Hz or 25 Hz subject caches from the raw archive")
    prep.add_argument("--archive", type=Path, required=True,
                      help="Local PPG-DaLiA archive.zip; kept outside this model-only repo")
    prep.add_argument("--cache", type=Path, default=None)
    prep.add_argument("--fs", type=int, choices=(25, 64), default=64)
    prep.add_argument("--subjects", default=",".join(SUBJECTS))
    prep.add_argument("--force", action="store_true")
    run = sub.add_parser("loso", help="Train HR model and evaluate held-out subjects")
    run.add_argument("--cache", type=Path, default=None)
    run.add_argument("--fs", type=int, choices=(25, 64), default=64)
    run.add_argument("--output", type=Path, default=DEFAULT_RUNS / time.strftime("%Y%m%d_%H%M%S"))
    run.add_argument("--folds", default=",".join(SUBJECTS))
    run.add_argument("--epochs", type=int, default=40)
    run.add_argument("--patience", type=int, default=6)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--lr", type=float, default=1e-3)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--max-train-windows", type=int, default=None,
                     help="Debug-only cap; marks results non-final")
    run.add_argument("--max-eval-windows", type=int, default=None,
                     help="Debug-only cap; marks results non-final")
    run.add_argument("--artifact-annotations", type=Path, default=None,
                     help="Directory with subject-provenanced S*.npz artifact masks")
    run.add_argument("--tinyppg-model-file", type=Path, default=None,
                     help="External cited TinyPPG model.py; required with artifact annotations")
    run.add_argument("--artifact-epochs", type=int, default=30)
    run.add_argument("--artifact-batch-size", type=int, default=16)
    return p


def chosen_subjects(value: str) -> list[str]:
    subjects = [s.strip().upper() for s in value.split(",") if s.strip()]
    if len(subjects) != len(set(subjects)) or not subjects or not set(subjects) <= set(SUBJECTS):
        raise ValueError(f"Invalid subject list: {value}")
    return subjects


def device_for(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return torch.device("cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu")


def prepare(args: argparse.Namespace) -> None:
    args.cache = args.cache or cache_for(args.fs)
    members = archive_subjects(args.archive)
    requested = chosen_subjects(args.subjects)
    missing = set(requested) - set(members)
    if missing:
        raise ValueError(f"Archive lacks subjects: {sorted(missing)}")
    rows = []
    for subject in requested:
        dest = args.cache / f"{subject}.npz"
        if dest.exists() and not args.force:
            print(f"{subject}: cached at {dest}", flush=True)
            continue
        row = prepare_subject(args.archive, members[subject], dest, fs=args.fs)
        rows.append(row)
        print(row, flush=True)
    if rows:
        args.cache.mkdir(parents=True, exist_ok=True)
        (args.cache / "last_prepare.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def holdout_split(test_subject: str) -> tuple[list[str], str]:
    """One validation subject is chosen deterministically within each test fold."""
    index = SUBJECTS.index(test_subject)
    val_subject = SUBJECTS[(index + 1) % len(SUBJECTS)]
    train_subjects = [s for s in SUBJECTS if s not in (test_subject, val_subject)]
    return train_subjects, val_subject


def combine(cache: Path, subjects: list[str], fs: int = 64) -> tuple[np.ndarray, np.ndarray]:
    records = [load_subject(cache / f"{s}.npz", expected_fs=fs) for s in subjects]
    return np.concatenate([r[0] for r in records]), np.concatenate([r[1] for r in records])


def verify_annotation_alignment(annotation_dir: Path, cache: Path) -> None:
    """The artifact masks must describe the exact HR windows in each subject cache."""
    for subject in SUBJECTS:
        prepared, _, _ = load_subject(cache / f"{subject}.npz", expected_fs=64)
        with np.load(annotation_dir / f"{subject}.npz", allow_pickle=False) as data:
            annotated = np.asarray(data["x"], dtype=np.float32)
            mask = np.asarray(data["artifact_mask"])
            subject_id = str(data["subject_id"].item())
            sampling_rate = int(data["fs"].item())
        if subject_id != subject or sampling_rate != 64:
            raise ValueError(f"{subject}: artifact annotations have wrong subject or sample rate")
        if annotated.shape != prepared.shape or mask.shape != prepared.shape:
            raise ValueError(f"{subject}: artifact masks must cover every prepared HR window")
        if not np.array_equal(annotated, prepared):
            raise ValueError(f"{subject}: artifact and HR windows differ; shared input contract failed")


def cap_windows(x: np.ndarray, y: np.ndarray, n: int | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n is None or len(x) <= n:
        return x, y
    if n <= 0:
        raise ValueError("Window cap must be positive")
    indices = np.sort(np.random.default_rng(seed).choice(len(x), n, replace=False))
    return x[indices], y[indices]


def predict(model: HeartRateCNN, x: np.ndarray, batch_size: int,
            device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            out.extend(model(torch.from_numpy(x[start:start+batch_size]).to(device)).cpu().numpy().tolist())
    return np.asarray(out, dtype=np.float64)


def fit_hr(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
           args: argparse.Namespace, device: torch.device, checkpoint: Path,
           initial_checkpoint: Path | None = None) -> tuple[HeartRateCNN, list[dict]]:
    model = HeartRateCNN().to(device)
    if initial_checkpoint is not None:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        if initial.get("fs") != args.fs or initial.get("dataset") != "ppg_dalia":
            raise ValueError("Watch transfer requires a PPG-DaLiA checkpoint trained at 25 Hz")
        model.load_state_dict(initial["model_state"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                        batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    best, wait, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
        val_mae = metrics(y_val, predict(model, x_val, args.batch_size, device))["mae"]
        row = {"epoch": epoch, "train_loss": total / len(x_train), "val_mae": val_mae}
        history.append(row)
        print(f"HR epoch {epoch}: {row}", flush=True)
        if val_mae < best - 1e-4:
            best, wait = val_mae, 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "fs": args.fs,
                        "dataset": getattr(args, "dataset", "ppg_dalia"),
                        "model_name": "PulseBlockHeartRateCNN", "best_epoch": epoch,
                        "validation_mae": best}, checkpoint)
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model_state"])
    model.eval()
    return model, history


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    if len(y) == 0:
        return {"n": 0, "mae": None, "rmse": None, "bias": None}
    error = np.asarray(prediction, np.float64) - np.asarray(y, np.float64)
    return {"n": len(error), "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))), "bias": float(np.mean(error))}


def cleaned_predictions(model: HeartRateCNN, x: np.ndarray, probabilities: np.ndarray,
                        threshold: float, min_seconds: int, device: torch.device,
                        fs: int = 64) -> np.ndarray:
    result = np.full(len(x), np.nan, np.float64)
    model.eval()
    with torch.inference_mode():
        for i, (signal, probability) in enumerate(zip(x, probabilities)):
            crop = longest_clean_crop(signal, probability, threshold, min_seconds, fs=fs)
            if crop is not None:
                tensor = torch.from_numpy(np.asarray(crop, np.float32))[None].to(device)
                result[i] = float(model(tensor).item())
    return result


def calibrate(model: HeartRateCNN, detector, x_val: np.ndarray, y_val: np.ndarray,
              batch_size: int, device: torch.device, fs: int = 64) -> dict:
    probabilities = detector_probabilities(detector, x_val, device, batch_size)
    candidates = []
    for threshold in (0.3, 0.5, 0.7, 0.9, 0.95):
        for min_seconds in (8, 12, 16):
            pred = cleaned_predictions(model, x_val, probabilities, threshold, min_seconds,
                                       device, fs=fs)
            accepted = np.isfinite(pred)
            score = metrics(y_val[accepted], pred[accepted])
            candidates.append({"threshold": threshold, "min_clean_seconds": min_seconds,
                               "coverage": float(np.mean(accepted)), "mae": score["mae"]})
    viable = [c for c in candidates if c["coverage"] >= 0.5]
    if not viable:
        raise ValueError("No artifact threshold reached 50% validation coverage; detector is unsuitable")
    selected = min(viable, key=lambda c: (c["mae"], -c["coverage"], c["threshold"]))
    return {"selected": selected, "candidates": candidates,
            "rule": "lowest validation MAE subject to at least 50% validation coverage"}


def run_fold(test_subject: str, args: argparse.Namespace, device: torch.device) -> dict:
    train_subjects, val_subject = holdout_split(test_subject)
    fold_dir = args.output / f"fold_{test_subject}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train = combine(args.cache, train_subjects, args.fs)
    x_val, y_val = combine(args.cache, [val_subject], args.fs)
    x_test, y_test = combine(args.cache, [test_subject], args.fs)
    x_train, y_train = cap_windows(x_train, y_train, args.max_train_windows, args.seed)
    x_val, y_val = cap_windows(x_val, y_val, args.max_eval_windows, args.seed+1)
    x_test, y_test = cap_windows(x_test, y_test, args.max_eval_windows, args.seed+2)
    model, history = fit_hr(x_train, y_train, x_val, y_val, args, device, fold_dir / "hr_best.pt")
    (fold_dir / "hr_history.json").write_text(json.dumps(history, indent=2))
    started = time.perf_counter()
    raw = predict(model, x_test, args.batch_size, device)
    inference_ms = 1000 * (time.perf_counter() - started) / len(x_test)
    spectral = np.asarray([spectral_baseline(x, fs=args.fs) for x in x_test])
    row = {"test_subject": test_subject, "val_subject": val_subject,
           "train_subjects": train_subjects, "train_windows": len(x_train),
           "val_windows": len(x_val), "test_windows": len(x_test),
           "raw": metrics(y_test, raw),
           "spectral_comparator": metrics(y_test, spectral),
           "hr_parameters": sum(p.numel() for p in model.parameters()),
           "cnn_inference_ms_per_window": inference_ms,
           "status": "debug" if args.max_train_windows or args.max_eval_windows else "complete"}
    predictions = [{"subject": test_subject, "index": i, "target_bpm": float(y),
                    "raw_bpm": float(r), "spectral_bpm": float(s)}
                   for i, (y, r, s) in enumerate(zip(y_test, raw, spectral))]
    if args.artifact_annotations is not None:
        detector_path = fold_dir / "artifact_best.pt"
        train_detector(args.artifact_annotations, train_subjects, val_subject, detector_path,
                       args.artifact_epochs, args.artifact_batch_size, device, args.seed,
                       args.tinyppg_model_file)
        detector = load_detector(detector_path, test_subject, device, args.tinyppg_model_file)
        calibration = calibrate(model, detector, x_val, y_val, args.batch_size, device)
        (fold_dir / "artifact_calibration.json").write_text(json.dumps(calibration, indent=2))
        selected = calibration["selected"]
        probabilities = detector_probabilities(detector, x_test, device, args.batch_size)
        cleaned = cleaned_predictions(model, x_test, probabilities, selected["threshold"],
                                      selected["min_clean_seconds"], device)
        accepted = np.isfinite(cleaned)
        row["artifact"] = {"coverage": float(np.mean(accepted)),
                           "accepted": int(accepted.sum()), "rejected": int((~accepted).sum()),
                           "raw_on_accepted": metrics(y_test[accepted], raw[accepted]),
                           "cleaned_on_accepted": metrics(y_test[accepted], cleaned[accepted]),
                           "calibration": selected,
                           "detector_parameters": sum(p.numel() for p in detector.parameters())}
        for record, estimate, keep in zip(predictions, cleaned, accepted):
            record["accepted"] = bool(keep)
            record["cleaned_bpm"] = float(estimate) if keep else ""
    with (fold_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)
    (fold_dir / "metrics.json").write_text(json.dumps(row, indent=2))
    return row


def loso(args: argparse.Namespace) -> None:
    args.cache = args.cache or cache_for(args.fs)
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("Epochs, patience, and batch size must be positive")
    folds = chosen_subjects(args.folds)
    missing = [s for s in SUBJECTS if not (args.cache / f"{s}.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"Prepare all 15 subject caches first; missing {missing}")
    if args.artifact_annotations is not None:
        if args.tinyppg_model_file is None or not args.tinyppg_model_file.is_file():
            raise FileNotFoundError("Provide an external TinyPPG model.py with --tinyppg-model-file")
        if args.fs != 64:
            raise ValueError("The artifact training path currently requires 64 Hz subject masks")
        missing_masks = [s for s in SUBJECTS if not (args.artifact_annotations / f"{s}.npz").is_file()]
        if missing_masks:
            raise FileNotFoundError(
                "Strict artifact LOSO requires subject-provenanced 64 Hz masks; "
                f"missing {missing_masks} in {args.artifact_annotations}"
            )
        verify_annotation_alignment(args.artifact_annotations, args.cache)
    device = device_for(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["torch"] = torch.__version__
    config["device_resolved"] = str(device)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    rows = []
    for fold in folds:
        print(f"Starting held-out {fold}; training/validation excludes it", flush=True)
        row = run_fold(fold, args, device)
        rows.append(row)
        print(f"{fold}: {row['raw']} artifact={row.get('artifact', 'not evaluated')}", flush=True)
    summary = {"folds_completed": len(rows), "folds_expected": len(folds),
               "all_folds_complete": len(rows) == len(SUBJECTS) and all(r["status"] == "complete" for r in rows),
               "raw_subject_mean_mae": float(np.mean([r["raw"]["mae"] for r in rows])),
               "spectral_subject_mean_mae": float(np.mean([r["spectral_comparator"]["mae"] for r in rows])),
               "artifact_folds": sum("artifact" in r for r in rows), "folds": rows}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.output / 'summary.json'}", flush=True)


def main() -> None:
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        loso(args)


if __name__ == "__main__":
    main()
