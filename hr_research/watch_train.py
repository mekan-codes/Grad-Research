"""Separate 25 Hz watch study: external public-model assessment or local fine-tuning.

Benchmark mode uses the verified external TA detector at its fixed operating
point, trains HR after freezing it, and reports error together with coverage.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from argparse import Namespace
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import torch

from .model import (ARCHITECTURES, MODEL_VERSION, QUALITY_MODEL_VERSION, TEMPORAL_MODEL_VERSION, architecture_metadata,
                    pulse_peak_baseline, spectral_baseline)
from .artifact import (SegmentationOnlyDetector, accepted_crops, load_watch_detector,
                       watch_detector_probabilities)
from .data import SUBJECTS, load_subject
from .training import (device_for, fit_hr, load_hr_checkpoint, metrics, predict,
                       seed_everything, sha256_file, write_json)
from .run import macro_metrics


@contextmanager
def keep_training_awake(enabled):
    """Hold a temporary Windows execution request; restore it when training ends."""
    if not enabled or sys.platform != "win32":
        yield
        return
    import ctypes
    kernel = ctypes.windll.kernel32
    if not kernel.SetThreadExecutionState(0x80000001):
        raise OSError("Could not request awake state for the overnight training process")
    try:
        yield
    finally:
        kernel.SetThreadExecutionState(0x80000000)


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
            activity = (np.asarray(data["activity"], str) if "activity" in data
                        else np.full(len(y), "UNKNOWN"))
        if fs != 25 or x.ndim != 2 or x.shape[1] != 750 or y.shape != (len(x),):
            raise ValueError(f"{path}: expected 25 Hz, 750-sample labeled windows")
        if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{path}: missing or nonfinite windows/labels")
        if len(activity) != len(y) or not subject or not session:
            raise ValueError(f"{path}: missing subject/session provenance or misaligned optional activity")
        if (subject, session) in seen_sessions:
            raise ValueError(f"Duplicate session: {session}")
        seen_sessions.add((subject, session))
        grouped[subject]["x"].append(x)
        grouped[subject]["y"].append(y)
        grouped[subject]["activity"].extend(activity.tolist())
        grouped[subject]["session"].extend([session] * len(y))
    return {subject: {"x": np.concatenate(items["x"]), "y": np.concatenate(items["y"]),
                      "activity": items["activity"], "session": items["session"]}
            for subject, items in grouped.items()}


def concatenate(records, subjects):
    return np.concatenate([records[s]["x"] for s in subjects]), np.concatenate([records[s]["y"] for s in subjects])


def session_partition(records, subjects, validation_sessions, *, validation=False):
    """Hold out one complete session per training person, before window batching."""
    xs, ys = [], []
    for subject in subjects:
        row = records[subject]
        held_out = np.asarray(row["session"]) == validation_sessions[subject]
        if not held_out.any() or held_out.all():
            raise ValueError(f"{subject}: need the named validation session and another training session")
        keep = held_out if validation else ~held_out
        xs.append(row["x"][keep])
        ys.append(row["y"][keep])
    return np.concatenate(xs), np.concatenate(ys)


def orient_watch_records(records, training_people, validation_sessions, args, device):
    """Choose a shared sensor-polarity adapter without seeing the test arrays.

    The public reference is a raw CNN, never TinyPPG or a watch-fitted model.
    Apply the selected 1-x transform identically to TinyPPG, HR and baselines.
    This preserves the prepared range, sample timing and every ECG target.
    """
    mode = args.watch_polarity
    report = {"requested": mode, "test_used_for_selection": False,
              "transform": "identity", "validation_people": sorted(training_people)}
    inverted = mode == "inverted"
    if mode == "validation":
        checkpoint = torch.load(args.polarity_reference, map_location="cpu", weights_only=True)
        origin = checkpoint.get("provenance", {})
        if (checkpoint.get("dataset") != "ppg_dalia" or origin.get("stage") != "public_hr_pretraining" or
                origin.get("path") != "raw" or origin.get("test_subject") is not None or
                not origin.get("train_subjects") or not set(origin["train_subjects"]) <= set(SUBJECTS) or
                origin.get("validation_subject") not in SUBJECTS or
                origin["validation_subject"] in origin["train_subjects"]):
            raise ValueError("Polarity selection requires a verified public-only raw CNN reference")
        model = load_hr_checkpoint(args.polarity_reference, 25, device, public_only=True,
                                   expected_version=MODEL_VERSION)
        x_val, y_val = session_partition(records, training_people, validation_sessions, validation=True)
        original = metrics(y_val, predict(model, x_val, args.batch_size, device))
        flipped = metrics(y_val, predict(model, 1 - x_val, args.batch_size, device))
        inverted = flipped["mae"] < original["mae"]
        report.update({"reference_checkpoint": str(args.polarity_reference.resolve()),
                       "reference_checkpoint_sha256": sha256_file(args.polarity_reference),
                       "reference_has_no_watch_training": True,
                       "validation_sessions": {s: validation_sessions[s] for s in training_people},
                       "original_validation": original, "inverted_validation": flipped,
                       "criterion": "lower full-cohort validation MAE; ties preserve original polarity"})
    if inverted:
        report["transform"] = "1-x after per-window MinMax; unchanged timing and targets"
        records = {p: {**row, "x": (1 - row["x"]).astype(np.float32)} for p, row in records.items()}
    print(f"WATCH POLARITY: {report['transform']}; selected using {sorted(training_people)} only", flush=True)
    return records, report


def available_metrics(target, prediction) -> dict:
    prediction = np.asarray(prediction, np.float64)
    valid = np.isfinite(prediction)
    return {**metrics(np.asarray(target)[valid], prediction[valid]),
            "coverage": float(valid.mean()) if len(valid) else 0.0,
            "eligible_windows": len(valid)}


def tinyppg_peak_comparison(x, y, probabilities, threshold=.5, min_seconds=8):
    """Run the identical pulse detector before/after contiguous crop selection.

    Never concatenate disjoint clean intervals: that would invent pulse timing.
    Targets stay the original 30-second ECG HR for this fixed-window task.
    """
    crops, indices, bounds = accepted_crops(x, probabilities, threshold, min_seconds,
                                          25, clean_at_threshold=True)
    full = np.asarray([pulse_peak_baseline(signal, 25) for signal in x])
    cropped, gated = np.full(len(y), np.nan), np.full(len(y), np.nan)
    cropped[indices] = [pulse_peak_baseline(signal, 25) for signal in crops]
    gated[indices] = full[indices]
    common = np.isfinite(full) & np.isfinite(cropped)
    report = {"total_windows": len(y), "accepted_windows": len(indices),
              "detector_acceptance": len(indices) / len(y),
              "full_peaks": available_metrics(y, full),
              "gated_full_peaks": available_metrics(y, gated),
              "tinyppg_crop_peaks": available_metrics(y, cropped),
              "paired_full_peaks": metrics(y[common], full[common]),
              "paired_crop_peaks": metrics(y[common], cropped[common]),
              "paired_windows": int(common.sum()), "paired_coverage": float(common.mean())}
    return report, full, cropped, indices, bounds


def run_tinyppg_peaks(args, records, device):
    """External frozen-detector assessment; no HR-network fitting is performed."""
    detector, detector_source = load_watch_detector(args.tinyppg_package, device)
    fingerprints = {p.name: sha256_file(p) for p in sorted(args.prepared_dir.glob("*.npz"))}
    cached = args.detector_results
    if cached is not None:
        source_config = json.loads((cached / "config.json").read_text())
        if source_config.get("watch_polarity", "original") != "original":
            raise ValueError("Legacy peak-cache replay requires original watch polarity; use the adapted benchmark's paired peak results")
        if (source_config.get("prepared_sha256") != fingerprints or
                source_config.get("detector") != detector_source):
            raise ValueError("Cached detector outputs differ in prepared data or detector provenance")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "prepared_sha256": fingerprints, "detector": detector_source,
              "evaluation": "Frozen external TinyPPG, watch participants scored separately; not public 15-fold LOSO",
              "detector_frozen": True, "hr_network_training": False,
              "threshold_calibrated_locally": False, "test_used_for_selection": False,
              "target": "original 30-second ECG BPM, including when input is shorter",
              "source_sha256": {n: sha256_file(Path(__file__).with_name(n))
                                  for n in ("watch_train.py", "model.py", "artifact.py")},
              "cached_detector_sha256": {s: sha256_file(cached / f"subject_{s}/detector_predictions.npz")
                                          for s in records} if cached is not None else None}
    write_json(args.output / "config.json", config)
    rows = []
    methods = ("full_peaks", "gated_full_peaks", "tinyppg_crop_peaks", "paired_full_peaks", "paired_crop_peaks")
    for person, record in sorted(records.items()):
        x, y = record["x"], record["y"]
        if cached is not None:
            with np.load(cached / f"subject_{person}/detector_predictions.npz", allow_pickle=False) as saved:
                probabilities = saved["artifact_probability"]
        else:
            probabilities = watch_detector_probabilities(detector, x, args.detector_batch_size, device)
        report, full, cropped, indices, bounds = tinyppg_peak_comparison(
            x, y, probabilities, args.tinyppg_threshold, args.min_clean_seconds)
        rows.append({"person": person, **report})
        folder = args.output / f"subject_{person}"
        folder.mkdir()
        write_json(folder / "metrics.json", rows[-1])
        selected = dict(zip(indices.tolist(), bounds))
        with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["person", "session", "window_index", "target_bpm",
                "full_peak_bpm", "tinyppg_crop_peak_bpm", "accepted", "paired", "crop_start_s", "crop_end_s", "status"])
            writer.writeheader()
            for i, target in enumerate(y):
                left, right = selected.get(i, (None, None))
                writer.writerow({"person": person, "session": record["session"][i], "window_index": i,
                    "target_bpm": float(target), "full_peak_bpm": float(full[i]) if np.isfinite(full[i]) else "",
                    "tinyppg_crop_peak_bpm": float(cropped[i]) if np.isfinite(cropped[i]) else "",
                    "accepted": i in selected, "paired": bool(np.isfinite(full[i]) and np.isfinite(cropped[i])),
                    "crop_start_s": left / 25 if left is not None else "",
                    "crop_end_s": right / 25 if right is not None else "",
                    "status": "no_clean_crop" if left is None else
                              ("estimated" if np.isfinite(cropped[i]) else "insufficient_pulse_intervals")})
        print(f"{person}: full peaks={report['full_peaks']}; TinyPPG/crop peaks={report['tinyppg_crop_peaks']}; "
              f"paired full={report['paired_full_peaks']['mae']}, paired crop={report['paired_crop_peaks']['mae']}", flush=True)
    summary = {"status": "complete", "mode": "tinyppg-peaks", "subjects": rows,
               **{m: macro_metrics(rows, m) for m in methods},
               "eligible_windows": sum(r["total_windows"] for r in rows),
               "accepted_windows": sum(r["accepted_windows"] for r in rows),
               "estimated_windows": sum(r["tinyppg_crop_peaks"]["n"] for r in rows),
               "paired_windows": sum(r["paired_windows"] for r in rows)}
    write_json(args.output / "summary.json", summary)
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["person", "method", "n", "mae", "rmse", "bias", "coverage_of_all_windows"])
        writer.writeheader()
        for row in rows:
            for method in methods:
                values = row[method]
                writer.writerow({"person": row["person"], "method": method,
                    **{k: values[k] for k in ("n", "mae", "rmse", "bias")},
                    "coverage_of_all_windows": values["n"] / row["total_windows"]})


def run_tinyppg_validation(args, records, device):
    """Acceptance diagnostic on training-side validation sessions only.

    Use the existing full-window CNN as a fixed proxy to inspect crop error
    versus coverage. This does not train the final crop CNN or select a winner.
    """
    source = args.detector_results
    config = json.loads((source / "config.json").read_text())
    if config.get("watch_polarity", "original") != "original":
        raise ValueError("Legacy validation proxy requires original watch polarity; use benchmark acceptance calibration")
    _, detector_source = load_watch_detector(args.tinyppg_package, device)
    fingerprints = {p.name: sha256_file(p) for p in sorted(args.prepared_dir.glob("*.npz"))}
    if (config.get("architecture") != "compact" or config.get("prepared_sha256") != fingerprints or
            config.get("detector") != detector_source):
        raise ValueError("Validation diagnostic requires matching compact-model data and detector provenance")
    validation_sessions = config["validation_sessions"]
    if set(validation_sessions) != set(records):
        raise ValueError("Validation diagnostic participant/session partition differs")
    thresholds = (.3, .5, .7, .9, .95)
    rows, folds = [], []
    for test_person in sorted(records):
        training = sorted(set(records) - {test_person})
        path = source / f"subject_{test_person}/raw/hr_best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        origin = saved.get("provenance", {})
        expected_sessions = {s: validation_sessions[s] for s in training}
        if (origin.get("test_subject") != test_person or origin.get("train_subjects") != training or
                origin.get("validation_sessions") != expected_sessions):
            raise ValueError("Validation diagnostic HR checkpoint has a different participant/session partition")
        model = load_hr_checkpoint(path, 25, device, expected_version=ARCHITECTURES["compact"])
        x_val, y_val = session_partition(records, training, validation_sessions, validation=True)
        chunks, cached_hashes = [], {}
        for person in training:
            cached = source / f"subject_{person}/detector_predictions.npz"
            with np.load(cached, allow_pickle=False) as data:
                probability = data["artifact_probability"]
            if probability.shape != records[person]["x"].shape:
                raise ValueError("Cached validation probabilities do not match prepared PPG")
            keep = np.asarray(records[person]["session"]) == validation_sessions[person]
            chunks.append(probability[keep])
            cached_hashes[person] = sha256_file(cached)
        probabilities = np.concatenate(chunks)
        baseline = metrics(y_val, predict(model, x_val, args.batch_size, device))
        folds.append({"test_person_excluded": test_person, "validation_sessions": expected_sessions,
                      "validation_total": len(y_val), "full_window_validation": baseline,
                      "hr_checkpoint_sha256": sha256_file(path), "cached_probability_sha256": cached_hashes})
        for threshold in thresholds:
            crops, indices, _ = accepted_crops(x_val, probabilities, threshold,
                args.min_clean_seconds, 25, clean_at_threshold=True)
            predicted = predict(model, crops, args.batch_size, device) if crops else np.array([])
            score = metrics(y_val[indices], predicted)
            rows.append({"test_person_excluded": test_person, "threshold": threshold,
                         "min_clean_seconds": args.min_clean_seconds, "validation_total": len(y_val),
                         "coverage": len(indices) / len(y_val), **score})
        print(f"VALIDATION ONLY: excluded={test_person}; sessions={expected_sessions}; "
              f"full-window validation MAE={baseline['mae']:.3f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {**vars(args), "prepared_sha256": fingerprints,
               "detector": detector_source, "thresholds": thresholds,
               "source_sha256": sha256_file(Path(__file__))})
    write_json(args.output / "summary.json", {"status": "complete", "mode": "tinyppg-validate",
               "test_predictions_computed": False, "operating_point_selected": False,
               "proxy_model": "existing full-window compact CNN for each outer fold",
               "purpose": "inspect validation crop MAE versus coverage before training the proposed crop CNN",
               "folds": folds, "candidates": rows})
    with (args.output / "validation_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_hr(x_train, y_train, x_val, y_val, args, device, folder, provenance,
              initial_checkpoint=None, quality_train=None, quality_val=None):
    """Select on validation; retain one best checkpoint and all trial histories."""
    folder.mkdir(parents=True, exist_ok=False)
    candidate_path = folder / ".candidate.pt"
    candidate_history = folder / ".candidate_history.json"
    trials, selected = [], None
    for strategy in args.fine_tune_strategies:
        for lr in args.lr_candidates or [args.lr]:
            print(f"HR selection [{folder.name}] strategy={strategy} learning rate={lr:g}", flush=True)
            candidate = Namespace(**{**vars(args), "lr": lr, "fine_tune_strategy": strategy})
            _, history = fit_hr(x_train, y_train, x_val, y_val, candidate, device,
                                candidate_path, initial_checkpoint=initial_checkpoint,
                                history_path=candidate_history,
                                **({"quality_train": quality_train, "quality_val": quality_val}
                                   if quality_train is not None else {}),
                                provenance={**provenance, "lr": lr, "fine_tune_strategy": strategy,
                                            "initial_checkpoint_sha256": sha256_file(initial_checkpoint) if initial_checkpoint else None})
            saved = torch.load(candidate_path, map_location="cpu", weights_only=True)
            result = {"lr": lr, "fine_tune_strategy": strategy, "validation_mae": saved["validation_mae"],
                      "best_epoch": saved["best_epoch"], "epochs_completed": len(history)}
            trials.append({**result, "history": history})
            if selected is None or result["validation_mae"] < selected["validation_mae"]:
                selected = result
                shutil.copy2(candidate_path, folder / "hr_best.pt")
                write_json(folder / "hr_history.json", history)
            write_json(folder / "selection.json", {"trials": trials, "selected": selected,
                                                  "test_used_for_selection": False})
    candidate_path.unlink()
    candidate_history.unlink(missing_ok=True)
    write_json(folder / "selection.json", {"trials": trials, "selected": selected,
                                          "test_used_for_selection": False})
    return load_hr_checkpoint(folder / "hr_best.pt", 25, device), selected


def load_public_pretraining(cache: Path, validation_subject: str):
    """Public subjects are HR development data, never a claimed independent test."""
    manifest = json.loads((cache / "prepare_manifest.json").read_text())
    if manifest.get("fs") != 25 or validation_subject not in SUBJECTS:
        raise ValueError("Public pretraining requires the 25 Hz cache and a valid validation subject")
    rows = {row["subject"]: row for row in manifest["subjects"]}
    if set(rows) != set(SUBJECTS):
        raise ValueError("Public pretraining requires all 15 subject caches")
    records, hashes = {}, {}
    for subject in SUBJECTS:
        path = cache / f"{subject}.npz"
        hashes[subject] = sha256_file(path)
        if hashes[subject] != rows[subject]["cache_sha256"]:
            raise ValueError(f"Public cache fingerprint mismatch: {subject}")
        x, y, _ = load_subject(path, expected_fs=25)
        records[subject] = {"x": x, "y": y}
    return records, {"cache_sha256": hashes, "validation_subject": validation_subject,
                     "train_subjects": [s for s in SUBJECTS if s != validation_subject],
                     "public_test_evaluation": False,
                     "reason": "External TinyPPG trained on public data; independent evaluation uses watch people"}


def select_acceptance(x_train, y_train, x_val, y_val, train_p, val_p, args,
                      device, folder, provenance, initial_checkpoint=None):
    """Fit complete crop pipelines and select only on outer-training validation.

    A declared minimum coverage prevents selecting a tiny easy validation subset.
    Scores are conditional on each candidate's accepted subset, not segmentation
    accuracy. The held-out test arrays are deliberately absent from this API.
    """
    folder.mkdir(parents=True, exist_ok=False)
    trials, winner, selected_model = [], None, None
    for threshold in args.acceptance_thresholds:
        for seconds in args.min_clean_candidates:
            crops, ids, _ = accepted_crops(x_train, train_p, threshold, seconds, 25, clean_at_threshold=True)
            val_crops, val_ids, _ = accepted_crops(x_val, val_p, threshold, seconds, 25, clean_at_threshold=True)
            row = {"threshold": threshold, "min_clean_seconds": seconds,
                   "train_total": len(y_train), "train_accepted": len(ids),
                   "validation_total": len(y_val), "validation_accepted": len(val_ids),
                   "validation_coverage": len(val_ids) / len(y_val), "validation_mae": None}
            row["feasible"] = bool(len(ids) and len(val_ids) and
                                    row["validation_coverage"] >= args.min_validation_coverage)
            if row["feasible"]:
                name = f"threshold_{threshold:g}_seconds_{seconds}"
                print(f"ACCEPTANCE calibration [{provenance['test_subject']} excluded]: {name}; "
                      f"validation coverage={row['validation_coverage']:.1%}", flush=True)
                model, selection = select_hr(
                    crops, y_train[ids], val_crops, y_val[val_ids], args, device, folder / name,
                    {**provenance, "input": "longest accepted contiguous crops",
                     "detector_frozen_before_hr": True, "threshold": threshold,
                     "min_clean_seconds": seconds, "original_full_window_targets": True,
                     "acceptance_selected_on": "outer-training validation only"},
                    initial_checkpoint=initial_checkpoint)
                row.update({"validation_mae": selection["validation_mae"], "hr_selection": selection,
                            "checkpoint": str((folder / name / "hr_best.pt").resolve())})
                # Stable tie-break: MAE, then greater coverage, then stricter threshold.
                rank = (row["validation_mae"], -row["validation_coverage"], threshold, -seconds)
                if winner is None or rank < winner[0]:
                    winner, selected_model = (rank, dict(row)), model
            trials.append(row)
            write_json(folder / "calibration.json", {"trials": trials,
                "selected": winner[1] if winner else None, "test_used_for_selection": False,
                "min_validation_coverage": args.min_validation_coverage,
                "objective": "minimum accepted-window validation MAE subject to coverage constraint",
                "segmentation_calibration_ground_truth_available": False})
    if winner is None:
        raise ValueError("No acceptance candidate meets the declared validation coverage; do not evaluate the test fold")
    chosen = winner[1]
    target = folder.parent / "combined"
    target.mkdir()
    origin = Path(chosen["checkpoint"]).parent
    for name in ("hr_best.pt", "hr_history.json", "selection.json"):
        shutil.copy2(origin / name, target / name)
    acceptance = {key: chosen[key] for key in
                  ("train_total", "train_accepted", "validation_total", "validation_accepted")}
    return selected_model, chosen["hr_selection"], chosen["threshold"], chosen["min_clean_seconds"], acceptance


def pretrain_hr(args, records, provenance, detector, detector_source, device, reused=None):
    """Train the HR networks, not TinyPPG, before adapting to watch recordings."""
    train_subjects, validation = provenance["train_subjects"], provenance["validation_subject"]
    x_train, y_train = concatenate(records, train_subjects)
    x_val, y_val = concatenate(records, [validation])
    print(f"PUBLIC HR PRETRAINING: {len(train_subjects)} training people, validation={validation}; "
          f"{len(x_train)} training / {len(x_val)} validation windows", flush=True)
    initial, report = (reused if reused is not None else
                       ({}, {**provenance, "detector_frozen": True, "models": {}}))
    initial = dict(initial)
    report = {**report, "models": dict(report["models"]), "reused_paths": sorted(initial),
              "trained_this_run": [], "checkpoint_paths": {k: str(v.resolve()) for k, v in initial.items()}}
    variants = [] if "raw" in initial else [("raw", x_train, y_train, x_val, y_val, None, None)]
    if args.architecture == "compact" and "combined" not in initial:
        train_p = watch_detector_probabilities(detector, x_train, args.detector_batch_size, device)
        val_p = watch_detector_probabilities(detector, x_val, args.detector_batch_size, device)
        if args.hr_input == "quality":
            variants.append(("combined", x_train, y_train, x_val, y_val, 1 - train_p, 1 - val_p))
        else:
            train_crops, train_ids, _ = accepted_crops(x_train, train_p, args.tinyppg_threshold,
                                                     args.min_clean_seconds, 25, clean_at_threshold=True)
            val_crops, val_ids, _ = accepted_crops(x_val, val_p, args.tinyppg_threshold,
                                                 args.min_clean_seconds, 25, clean_at_threshold=True)
            if not len(train_ids) or not len(val_ids):
                raise ValueError("Public pretraining has no accepted training/validation crops at the declared operating point")
            variants.append(("combined", train_crops, y_train[train_ids], val_crops, y_val[val_ids], None, None))
    settings = Namespace(**{**vars(args), "dataset": "ppg_dalia", "epochs": args.pretrain_epochs,
                            "lr": args.pretrain_lr, "batch_size": args.pretrain_batch_size,
                            "patience": args.pretrain_patience, "fine_tune_strategy": "full"})
    (args.output / "pretraining").mkdir(parents=True, exist_ok=True)
    write_json(args.output / "pretraining" / "summary.json", report)
    for kind, train_x, train_y, val_x, val_y, train_q, val_q in variants:
        folder = args.output / "pretraining" / kind
        folder.mkdir(parents=True)
        print(f"PUBLIC HR PRETRAINING [{kind}]: {len(train_x)} training, {len(val_x)} validation examples", flush=True)
        model, history = fit_hr(train_x, train_y, val_x, val_y, settings, device,
                                folder / "hr_best.pt", history_path=folder / "hr_history.json",
                                **({"quality_train": train_q, "quality_val": val_q} if train_q is not None else {}),
                                provenance={**provenance, "stage": "public_hr_pretraining", "path": kind,
                                            "hr_input": args.hr_input if kind == "combined" else "raw",
                                            "test_subject": None, "detector_frozen_before_hr": True,
                                            "detector_checkpoint_sha256": detector_source["checkpoint_sha256"]})
        initial[kind] = folder / "hr_best.pt"
        report["trained_this_run"].append(kind)
        report["checkpoint_paths"][kind] = str(initial[kind].resolve())
        report["models"][kind] = {"training_examples": len(train_x), "validation_examples": len(val_x),
                                  "validation": metrics(val_y, predict(model, val_x, settings.batch_size, device, quality=val_q)),
                                  "epochs_completed": len(history), "checkpoint_sha256": sha256_file(initial[kind])}
        write_json(args.output / "pretraining" / "summary.json", report)
    return initial


def reuse_public_pretraining(args, provenance, detector_source, device):
    """Reuse public-only weights after checking source, data and recipe identities."""
    source = args.reuse_pretraining.resolve(strict=True)
    if (source / args.architecture / "config.json").is_file():
        source = source / args.architecture
    config = json.loads((source / "config.json").read_text())
    report = json.loads((source / "pretraining" / "summary.json").read_text())
    shared = ("fs", "seed", "pretrain_epochs", "pretrain_lr", "pretrain_batch_size", "pretrain_patience")
    model_sha = sha256_file(Path(__file__).with_name("model.py"))
    if (config.get("architecture") != args.architecture or
            config.get("hr_backend", "cnn") != getattr(args, "hr_backend", "cnn") or
            config.get("public_hr_pretraining") != provenance or
            config.get("source_sha256", {}).get("model.py") != model_sha or
            any(config.get(key) != getattr(args, key) for key in shared) or
            any(report.get(key) != value for key, value in provenance.items())):
        raise ValueError("Reused public pretraining differs in architecture, data, detector or recipe")
    initial = {}
    for kind in (("raw", "combined") if args.architecture == "compact" else ("raw",)):
        if kind == "combined" and (config.get("detector") != detector_source or
                config.get("hr_input", "crop") != args.hr_input or
                any(config.get(key) != getattr(args, key) for key in ("tinyppg_threshold", "min_clean_seconds"))):
            print("PUBLIC crop HR initialization must be retrained: detector/acceptance settings changed", flush=True)
            continue
        path = source / "pretraining" / kind / "hr_best.pt"
        if sha256_file(path) != report["models"][kind]["checkpoint_sha256"]:
            raise ValueError("Reused public checkpoint fingerprint mismatch")
        load_hr_checkpoint(path, 25, device, public_only=True,
                           expected_version=(TEMPORAL_MODEL_VERSION if getattr(args, "hr_backend", "cnn") == "gru" else
                                             QUALITY_MODEL_VERSION if kind == "combined" and args.hr_input == "quality"
                                             else ARCHITECTURES[args.architecture]))
        saved = torch.load(path, map_location="cpu", weights_only=True)
        origin = saved.get("provenance", {})
        if (saved.get("model_source_sha256") != model_sha or
                saved.get("fine_tune_strategy", "full") != "full" or
                origin.get("stage") != "public_hr_pretraining" or origin.get("path") != kind or
                origin.get("test_subject") is not None or
                (kind == "combined" and origin.get("detector_checkpoint_sha256") != detector_source["checkpoint_sha256"]) or
                any(origin.get(key) != value for key, value in provenance.items())):
            raise ValueError("Reused checkpoint is not the declared public-only HR initialization")
        initial[kind] = path
    print(f"REUSING VERIFIED PUBLIC HR PRETRAINING [{args.architecture}], paths={sorted(initial)}: {source}", flush=True)
    return initial, {**report, "models": {k: report["models"][k] for k in initial}, "reused_from": str(source),
                     "checkpoint_paths": {k: str(v) for k, v in initial.items()}}


def run_benchmark(args, records, validation_sessions, device):
    detector, detector_source = load_watch_detector(args.tinyppg_package, device)
    if args.segmentation_only_detector:
        detector = SegmentationOnlyDetector(detector)
    detector_runtime = {"training_projection_bypassed": args.segmentation_only_detector,
                        "retained_parameters": sum(p.numel() for p in detector.parameters()),
                        "checkpoint_parameters": detector_source.get("parameters"),
                        "segmentation_weights_changed": False}
    if args.public_cache is not None and args.init_checkpoint is not None:
        raise ValueError("Choose public pretraining or an existing public checkpoint, not both")
    public_records, public_provenance = (load_public_pretraining(args.public_cache, args.public_validation_subject)
                                        if args.public_cache is not None else (None, None))
    reused = (reuse_public_pretraining(args, public_provenance, detector_source, device)
              if args.reuse_pretraining is not None else None)
    fingerprints = {p.name: sha256_file(p) for p in sorted(args.prepared_dir.glob("*.npz"))}
    manifest_path = args.prepared_dir / "preparation_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if "sha256" in manifest and fingerprints != manifest["sha256"]:
        raise ValueError("Prepared dataset fingerprints differ; use a separate dataset version")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {**vars(args), "actual_device": str(device),
               "hr_architecture": architecture_metadata(args.architecture, args.hr_input, args.hr_backend),
               "tinyppg_hr_frontend": args.architecture == "compact",
               "prepared_sha256": fingerprints, "preparation_manifest": manifest,
               "validation_sessions": validation_sessions, "detector": detector_source,
               "detector_runtime": detector_runtime,
               "public_hr_pretraining": public_provenance,
               "source_sha256": {name: sha256_file(Path(__file__).with_name(name))
                                  for name in ("watch_train.py", "artifact.py", "training.py", "model.py")},
               "operating_point": {"artifact_probability_greater_than": args.tinyppg_threshold,
                                   "min_contiguous_clean_seconds": args.min_clean_seconds,
                                   "scope": "public crop initialization only; watch acceptance calibrated per fold"
                                            if args.acceptance_thresholds else "fixed watch and public acceptance",
                                   "watch_selection": {"thresholds": args.acceptance_thresholds,
                                                       "minimum_seconds": args.min_clean_candidates,
                                                       "minimum_validation_coverage": args.min_validation_coverage,
                                                       "test_used_for_selection": False},
                                   "threshold_source": ("TA supplied; fixed before local test evaluation"
                                                        if args.tinyppg_threshold == .5 else
                                                        "Declared fixed sensitivity setting; not an established optimum"),
                                   "local_artifact_calibration": False},
               "crop_target": ("full 30-second input and matching original 30-second ECG target"
                               if args.hr_input == "quality" else "original 30-second ECG target; not a crop-specific HR label"),
               "peak_baseline": "positive PPG peaks, 15% range prominence, 40-220 BPM, >=3 intervals"})
    initial = (pretrain_hr(args, public_records, public_provenance, detector, detector_source, device, reused=reused)
               if public_records is not None else {"raw": args.init_checkpoint, "combined": args.init_checkpoint})
    results = []
    methods = ("raw", "peak", "spectral_comparator", "raw_on_accepted",
               "combined_full_on_accepted", "combined", "peak_on_accepted", "spectral_on_accepted")
    quality_mode = args.architecture == "compact" and args.hr_input == "quality"
    if quality_mode:
        methods += ("quality_uniform", "combined_on_accepted")
    for subject in sorted(records):
        print(f"WATCH HR TRAINING: held-out test person={subject}", flush=True)
        folder = args.output / f"subject_{subject}"
        folder.mkdir()
        # 1. Exclude the test person; reserve whole validation sessions.
        training = sorted(set(records) - {subject})
        fold_records, orientation = orient_watch_records(records, training, validation_sessions, args, device)
        write_json(folder / "polarity_selection.json", orientation)
        x_train, y_train = session_partition(fold_records, training, validation_sessions)
        x_val, y_val = session_partition(fold_records, training, validation_sessions, validation=True)
        provenance = {"mode": "benchmark", "test_subject": subject, "train_subjects": training,
                      "stage": "watch_fine_tuning" if public_records is not None or args.init_checkpoint else "watch_training",
                      "watch_polarity": orientation,
                      "public_hr_pretraining": public_provenance,
                      "validation_sessions": {s: validation_sessions[s] for s in training},
                      "train_sessions": {s: sorted(set(records[s]["session"]) - {validation_sessions[s]}) for s in training},
                      "validation_people_overlap_training": True}
        # 2. Frozen TinyPPG supplies aligned probabilities; test person excluded.
        train_p = watch_detector_probabilities(detector, x_train, args.detector_batch_size, device)
        val_p = watch_detector_probabilities(detector, x_val, args.detector_batch_size, device)
        train_crops, train_ids, _ = accepted_crops(x_train, train_p, args.tinyppg_threshold,
                                                 args.min_clean_seconds, 25, clean_at_threshold=True)
        val_crops, val_ids, _ = accepted_crops(x_val, val_p, args.tinyppg_threshold,
                                             args.min_clean_seconds, 25, clean_at_threshold=True)
        acceptance = {"train_total": len(x_train), "train_accepted": len(train_ids),
                      "validation_total": len(x_val), "validation_accepted": len(val_ids)}
        write_json(folder / "training_acceptance.json", acceptance)
        # 3. Train the full-window control; validation chooses its LR/checkpoint.
        raw_model, raw_selection = select_hr(x_train, y_train, x_val, y_val, args, device,
                                             folder / "raw", {**provenance, "input": "full prepared windows"},
                                             initial_checkpoint=initial["raw"])
        crop_model, crop_selection = None, None
        threshold, min_seconds = args.tinyppg_threshold, args.min_clean_seconds
        # 4. The paper's crop path calibrates acceptance on validation, not test.
        if args.acceptance_thresholds:
            crop_model, crop_selection, threshold, min_seconds, acceptance = select_acceptance(
                x_train, y_train, x_val, y_val, train_p, val_p, args, device,
                folder / "acceptance_candidates", {**provenance,
                "detector_checkpoint_sha256": detector_source["checkpoint_sha256"]},
                initial_checkpoint=initial["combined"])
            write_json(folder / "training_acceptance.json", acceptance)
        elif quality_mode:
            crop_model, crop_selection = select_hr(
                x_train, y_train, x_val, y_val, args, device, folder / "combined",
                {**provenance, "input": "full windows with TinyPPG quality-weighted pooling",
                 "hr_input": "quality", "detector_frozen_before_hr": True,
                 "detector_checkpoint_sha256": detector_source["checkpoint_sha256"],
                 "target_interval_seconds": 30}, initial_checkpoint=initial["combined"],
                quality_train=1 - train_p, quality_val=1 - val_p)
        elif args.architecture == "compact" and len(train_ids) and len(val_ids):
            if any(p.requires_grad for p in detector.parameters()):
                raise ValueError("Detector must be frozen before accepted-crop HR training")
            crop_model, crop_selection = select_hr(
                train_crops, y_train[train_ids], val_crops, y_val[val_ids], args, device,
                folder / "combined", {**provenance, "input": "longest accepted contiguous crops",
                                      "detector_frozen_before_hr": True,
                                      "detector_checkpoint_sha256": detector_source["checkpoint_sha256"],
                                      "threshold": args.tinyppg_threshold, "min_clean_seconds": args.min_clean_seconds,
                                      "original_full_window_targets": True}, initial_checkpoint=initial["combined"])
        # 5. Evaluate once: errors, abstentions and fixed-checkpoint paired inputs.
        x, y = fold_records[subject]["x"], fold_records[subject]["y"]
        probability = watch_detector_probabilities(detector, x, args.detector_batch_size, device)
        crops, indices, bounds = accepted_crops(x, probability, threshold,
                                               min_seconds, 25, clean_at_threshold=True)
        raw = predict(raw_model, x, args.batch_size, device)
        peak = np.asarray([pulse_peak_baseline(window, 25) for window in x])
        spectral = np.asarray([spectral_baseline(window, 25) for window in x])
        combined = np.full(len(y), np.nan)
        paired_full = np.full(len(y), np.nan)
        uniform = np.full(len(y), np.nan)
        if quality_mode:
            combined = predict(crop_model, x, args.batch_size, device, quality=1 - probability)
            uniform = predict(crop_model, x, args.batch_size, device, quality=np.ones_like(x))
            paired_full[indices] = uniform[indices]
        elif crop_model is not None and len(indices):
            combined[indices] = predict(crop_model, crops, args.batch_size, device)
            paired_full[indices] = predict(crop_model, x[indices], args.batch_size, device)
        row = {**provenance, "raw": available_metrics(y, raw), "peak": available_metrics(y, peak),
               "spectral_comparator": available_metrics(y, spectral),
               "raw_on_accepted": available_metrics(y[indices], raw[indices]),
               "combined_full_on_accepted": available_metrics(y[indices], paired_full[indices]),
               "combined": available_metrics(y, combined),
               "peak_on_accepted": available_metrics(y[indices], peak[indices]),
               "spectral_on_accepted": available_metrics(y[indices], spectral[indices]),
               "test_acceptance": {"accepted": len(indices), "total": len(y),
                                   "coverage": len(indices) / len(y),
                                   "retained_sample_fraction": sum(map(len, crops)) / x.size,
                                   "mean_crop_seconds": float(np.mean([len(c) / 25 for c in crops])) if crops else None},
               "training_acceptance": acceptance,
               "selected_acceptance": {"threshold": threshold, "min_clean_seconds": min_seconds,
                   "source": "training-side validation" if args.acceptance_thresholds else "fixed sensitivity setting",
                   "test_used_for_selection": False},
               "raw_selection": raw_selection, "combined_selection": crop_selection,
               "combined_status": ("not_applicable_standalone_baseline" if args.architecture == "cornet" else
                                   ("evaluated" if crop_model is not None else "unavailable_no_training_or_validation_crops")),
               "external_detector_watch_pilot": True, "native64_framework_complete": False,
               "local_segmentation_validation_available": False,
               "ecg_reference_requires_trace_review": True}
        if quality_mode:
            row.update({"quality_uniform": available_metrics(y, uniform),
                        "combined_on_accepted": available_metrics(y[indices], combined[indices]),
                        "quality_input": "full 750 samples; continuous clean probabilities; no crop rejection",
                        "coverage_definition": "numeric availability; reliable-estimate coverage not certified",
                        "legacy_gate_is_diagnostic_only": True,
                        "zero_quality_fallback_windows": int(np.sum(np.sum(1 - probability, axis=1) == 0)),
                        "paired_control": "same quality-model checkpoint, full input with uniform pooling weights"})
        crop_bounds = dict(zip(indices.tolist(), bounds))
        np.savez_compressed(folder / "detector_predictions.npz", artifact_probability=probability,
                            accepted_indices=indices, crop_bounds=np.asarray(bounds, np.int64).reshape(-1, 2))
        with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = ["subject", "session", "window_index", "target_bpm", "raw_bpm", "peak_bpm",
                      "spectral_bpm", "accepted", "combined_bpm", "combined_full_bpm", "crop_start_s", "crop_end_s"]
            if quality_mode:
                fields += ["quality_uniform_bpm", "mean_clean_probability", "zero_quality_fallback"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for i, target in enumerate(y):
                left, right = crop_bounds.get(i, (None, None))
                values = [subject, records[subject]["session"][i], i, float(target),
                    float(raw[i]), float(peak[i]) if np.isfinite(peak[i]) else "", float(spectral[i]), i in crop_bounds,
                    float(combined[i]) if np.isfinite(combined[i]) else "",
                    float(paired_full[i]) if np.isfinite(paired_full[i]) else "",
                    left / 25 if left is not None else "", right / 25 if right is not None else ""]
                if quality_mode:
                    values += [float(uniform[i]), float(np.mean(1 - probability[i])), bool(np.sum(1 - probability[i]) == 0)]
                writer.writerow(dict(zip(fields, values)))
        write_json(folder / "metrics.json", row)
        results.append(row)
        summary = {"mode": "benchmark", "status": "complete" if len(results) == len(records) else "partial",
                   "public_hr_pretraining": public_provenance,
                   "subjects": results, **{key: macro_metrics(results, key) for key in methods},
                   "mean_window_coverage": float(np.mean([r["test_acceptance"]["coverage"] for r in results])),
                   "ecg_reference_requires_trace_review": True, "native64_framework_complete": False,
                   "hr_architecture": architecture_metadata(args.architecture, args.hr_input, args.hr_backend),
                   "published_hr_baseline_included": args.architecture == "cornet",
                   "note": ("Full-window quality-weighted HR: numeric availability is not reliable-estimate coverage; legacy gate is diagnostic."
                            if quality_mode else "Preliminary watch pilot: fixed external detector; no local segmentation validation; same original ECG targets for crops.")}
        if quality_mode:
            summary["numeric_availability_is_not_validated_reliability"] = True
        write_json(args.output / "summary.json", summary)
        print(f"{subject}: raw MAE={row['raw']['mae']:.3f}; combined={row['combined']}; acceptance={row['test_acceptance']}", flush=True)
    with (args.output / "results_by_person.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["person", "method", "n", "eligible_windows", "coverage", "mae", "rmse", "bias"])
        writer.writeheader()
        for row in results:
            for method in methods:
                writer.writerow({"person": row["test_subject"], "method": method, **row[method]})
    with (args.output / "overall_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        rows = [{"method": method, **summary[method]} for method in methods]
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_matched_comparison(args, records, validation_sessions, device):
    """One shared recipe, independent weights, identical evaluation cohorts."""
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "comparison.json", {"status": "running", "completed_architectures": [],
               "development_experiment": True, "test_results_previously_inspected": True,
               "selection": "validation only; new untouched participants needed for confirmation"})
    for architecture in ARCHITECTURES:
        print(f"MATCHED EXPERIMENT: {architecture}", flush=True)
        settings = Namespace(**{**vars(args), "architecture": architecture, "output": root / architecture})
        run_benchmark(settings, records, validation_sessions, device)
        write_json(root / "comparison.json", {"status": "running", "completed_architectures":
                   list(ARCHITECTURES)[:list(ARCHITECTURES).index(architecture) + 1],
                   "development_experiment": True, "test_results_previously_inspected": True})
    configs = [json.loads((root / name / "config.json").read_text()) for name in ARCHITECTURES]
    # Fail a comparison if any shared input or training setting drifted.
    excluded = {"architecture", "output", "hr_architecture", "tinyppg_hr_frontend"}
    if {k: v for k, v in configs[0].items() if k not in excluded} != {
            k: v for k, v in configs[1].items() if k not in excluded}:
        raise ValueError("The two architecture runs do not share the same protocol/data")
    rows = []
    for subject in sorted(records):
        predictions = {}
        for name in ARCHITECTURES:
            with (root / name / f"subject_{subject}" / "predictions.csv").open(newline="") as handle:
                predictions[name] = list(csv.DictReader(handle))
        reference = predictions["compact"]
        keys = ("subject", "session", "window_index", "target_bpm", "accepted", "crop_start_s", "crop_end_s", "peak_bpm", "spectral_bpm")
        if [[r[k] for k in keys] for r in reference] != [[r[k] for k in keys] for r in predictions["cornet"]]:
            raise ValueError("Published baseline and compact model evaluation cohorts differ")
        y = np.asarray([float(r["target_bpm"]) for r in reference])
        accepted = np.asarray([r["accepted"] == "True" for r in reference])
        peak_valid = np.asarray([bool(r["peak_bpm"]) for r in reference])
        for cohort, mask in (("all", np.ones(len(y), bool)), ("accepted", accepted),
                             ("peak_available", peak_valid), ("accepted_peak_available", accepted & peak_valid)):
            estimates = {f"{name}_full": [float(r["raw_bpm"]) for r in values]
                         for name, values in predictions.items()}
            if args.hr_input == "quality":
                estimates["compact_quality"] = [float(r["combined_bpm"]) for r in predictions["compact"]]
                estimates["quality_uniform_control"] = [float(r["quality_uniform_bpm"]) for r in predictions["compact"]]
            elif cohort.startswith("accepted"):
                estimates.update({f"{name}_crop": [float(r["combined_bpm"]) if r["combined_bpm"] else np.nan for r in values]
                                  for name, values in predictions.items() if name == "compact"})
            estimates["spectral"] = [float(r["spectral_bpm"]) for r in reference]
            if "peak_available" in cohort:
                estimates["pulse_peaks"] = [float(r["peak_bpm"]) if r["peak_bpm"] else np.nan for r in reference]
            for method, values in estimates.items():
                selected = np.asarray(values)[mask]
                if not np.isfinite(selected).all():
                    raise ValueError("A model is missing predictions on the shared comparison cohort")
                rows.append({"person": subject, "cohort": cohort, "method": method,
                             "coverage": float(mask.mean()), **metrics(y[mask], selected)})
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = []
    for cohort, method in sorted({(r["cohort"], r["method"]) for r in rows}):
        group = [r for r in rows if r["cohort"] == cohort and r["method"] == method]
        valid = [r["mae"] for r in group if r["mae"] is not None]
        aggregate.append({"cohort": cohort, "method": method, "windows": sum(r["n"] for r in group),
                          "mean_person_mae": float(np.mean(valid)) if valid else None})
    write_json(root / "comparison.json", {"status": "complete", "shared_protocol_verified": True,
               "tinyppg_hr_frontend_architectures": ["compact"], "published_baselines_standalone": True,
               "development_experiment": True, "test_results_previously_inspected": True,
               "selection": "validation only; new untouched participants needed for confirmation",
               "architectures": [architecture_metadata(n) for n in ARCHITECTURES], "results": aggregate})


def main() -> None:
    p = argparse.ArgumentParser(description="25 Hz watch HR training and external-detector benchmark")
    p.add_argument("prepared_dir", type=Path)
    p.add_argument("--mode", choices=("external", "fine-tune", "benchmark", "tinyppg-peaks", "tinyppg-validate"), default="external")
    p.add_argument("--detector-results", type=Path,
                   help="tinyppg-peaks/validate: benchmark architecture directory with verified detector probabilities")
    p.add_argument("--architecture", choices=(*ARCHITECTURES, "both"), default="compact",
                   help="HR architecture; both runs the matched compact/CorNET experiment")
    p.add_argument("--hr-input", choices=("crop", "quality"), default="crop",
                   help="Proposed compact HR: legacy crop inputs or full-window quality-weighted pooling")
    p.add_argument("--hr-backend", choices=("cnn", "gru"), default="cnn",
                   help="Compact model: original CNN or the report's optional small GRU/attention extension")
    p.add_argument("--watch-polarity", choices=("original", "inverted", "validation"), default="original",
                   help="Shared watch-input orientation; validation selects using an independent public CNN")
    p.add_argument("--polarity-reference", type=Path,
                   help="Public-only raw CNN checkpoint for training-side validation polarity selection")
    p.add_argument("--acceptance-thresholds", type=float, nargs="+", default=[],
                   help="Crop benchmark: calibrate these thresholds using training-side validation only")
    p.add_argument("--min-clean-candidates", type=int, nargs="+", default=[],
                   help="Crop benchmark: candidate minimum clean durations in seconds")
    p.add_argument("--min-validation-coverage", type=float, default=.5,
                   help="Declared coverage floor for acceptance calibration, not a guarantee of test coverage")
    p.add_argument("--tinyppg-package", type=Path, help="Verified TA bundle's TinyPPG directory")
    p.add_argument("--segmentation-only-detector", action="store_true",
                   help="Bypass TinyPPG's training-only projection; preserve segmentation weights/output")
    p.add_argument("--tinyppg-threshold", type=float, default=0.5)
    p.add_argument("--min-clean-seconds", type=int, default=8)
    p.add_argument("--detector-batch-size", type=int, default=16)
    p.add_argument("--lr-candidates", type=float, nargs="+", default=[], help="Benchmark validation-only learning-rate search")
    p.add_argument("--fine-tune-strategies", choices=("full", "head"), nargs="+", default=["full"],
                   help="Validation search: full encoder fine-tuning or frozen encoder/regression head only")
    p.add_argument("--public-cache", type=Path, help="Optional 25 Hz public HR pretraining before watch fine-tuning")
    p.add_argument("--reuse-pretraining", type=Path,
                   help="Previous benchmark results directory; verify/reuse its public HR weights without duplicating them")
    p.add_argument("--public-validation-subject", default="S15")
    p.add_argument("--pretrain-epochs", type=int, default=60)
    p.add_argument("--pretrain-lr", type=float, default=1e-3)
    p.add_argument("--pretrain-batch-size", type=int, default=64)
    p.add_argument("--pretrain-patience", type=int, default=8)
    p.add_argument("--init-checkpoint", type=Path, help="New-architecture 25 Hz public HR checkpoint")
    p.add_argument("--validation-session", action="append", default=[], metavar="PERSON=SESSION",
                   help="Repeat for every person: hold out that session on the training side of LOSO")
    p.add_argument("--output", type=Path,
                   default=Path(__file__).resolve().parents[1] / "runs" / time.strftime("watch_%Y%m%d_%H%M%S"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--keep-awake", action="store_true", help="Temporarily prevent Windows idle sleep during this run")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    if args.segmentation_only_detector and args.mode != "benchmark":
        p.error("Segmentation-only detector is a benchmark runtime option")
    if ((args.watch_polarity != "original" and args.mode != "benchmark") or
            (args.watch_polarity == "validation") != (args.polarity_reference is not None)):
        p.error("Watch polarity adaptation uses benchmark mode; validation requires --polarity-reference")
    if args.hr_backend == "gru" and (args.architecture != "compact" or args.hr_input != "crop"
                                     or args.mode != "benchmark"):
        p.error("The temporal extension belongs to compact crop benchmark mode")
    if args.acceptance_thresholds or args.min_clean_candidates:
        if (args.mode != "benchmark" or args.architecture != "compact" or args.hr_input != "crop" or
                not args.acceptance_thresholds or not args.min_clean_candidates or
                any(not 0 < t < 1 for t in args.acceptance_thresholds) or
                any(not 0 < s <= 30 for s in args.min_clean_candidates) or
                len(set(args.acceptance_thresholds)) != len(args.acceptance_thresholds) or
                len(set(args.min_clean_candidates)) != len(args.min_clean_candidates) or
                not 0 < args.min_validation_coverage <= 1):
            p.error("Acceptance calibration needs compact crop benchmark, valid unique thresholds/durations, and coverage in (0,1]")
    if args.hr_input == "quality" and (args.mode != "benchmark" or args.architecture == "cornet"):
        p.error("Quality-weighted input belongs to the proposed compact model in benchmark mode")
    if min(args.epochs, args.patience, args.batch_size, args.threads) <= 0 or args.lr <= 0:
        p.error("Training settings must be positive")
    if args.mode == "external" and args.init_checkpoint is None:
        p.error("External evaluation requires --init-checkpoint; local training is a separate --mode fine-tune study")
    args.fs, args.dataset = 25, "galaxy_watch_polar"
    records = load_prepared(args.prepared_dir)
    subjects = sorted(records)
    if args.mode == "tinyppg-validate":
        if (args.tinyppg_package is None or args.detector_results is None or len(records) < 3 or
                args.init_checkpoint is not None or args.public_cache is not None or args.validation_session or
                args.lr_candidates or args.reuse_pretraining is not None or
                args.fine_tune_strategies != ["full"] or
                not 0 < args.min_clean_seconds <= 30):
            p.error("Validation diagnostic needs TinyPPG, compact --detector-results, and >=3 prepared watch people; no fitting options")
        torch.set_num_threads(args.threads)
        with keep_training_awake(args.keep_awake):
            run_tinyppg_validation(args, records, device_for(args.device))
        return
    if args.mode == "tinyppg-peaks":
        if args.tinyppg_package is None or args.init_checkpoint is not None or args.public_cache is not None:
            p.error("TinyPPG/peaks needs --tinyppg-package and prepared watch data; no HR pretraining/checkpoint")
        if (not 0 < args.tinyppg_threshold < 1 or not 0 < args.min_clean_seconds <= 30 or
                args.detector_batch_size <= 0 or args.validation_session or args.lr_candidates or
                args.reuse_pretraining is not None or args.fine_tune_strategies != ["full"]):
            p.error("TinyPPG/peaks uses fixed acceptance settings, without fitting or validation search")
        torch.set_num_threads(args.threads)
        with keep_training_awake(args.keep_awake):
            run_tinyppg_peaks(args, records, device_for(args.device))
        return
    if args.detector_results is not None:
        p.error("--detector-results requires --mode tinyppg-peaks")
    if args.mode in {"fine-tune", "benchmark"} and len(subjects) < 3:
        raise ValueError("Fine-tuning needs at least three distinct people for train/validation/test")
    validation_sessions = {}
    for item in args.validation_session:
        person, separator, session = item.partition("=")
        if not separator or not session or person in validation_sessions:
            p.error("Use one --validation-session PERSON=SESSION per actual person")
        validation_sessions[person] = session
    if validation_sessions:
        if args.mode not in {"fine-tune", "benchmark"} or set(validation_sessions) != set(subjects):
            p.error("Session validation needs fine-tune mode and one named session for every person")
        session_partition(records, subjects, validation_sessions)  # Fail before creating outputs.
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    seed_everything(args.seed)
    if args.mode == "benchmark":
        if args.tinyppg_package is None or set(validation_sessions) != set(subjects):
            p.error("Benchmark needs --tinyppg-package and one named validation session per person")
        if (not 0 < args.tinyppg_threshold < 1 or not 0 < args.min_clean_seconds <= 30
                or args.detector_batch_size <= 0 or any(not np.isfinite(lr) or lr <= 0 for lr in args.lr_candidates)
                or len(set(args.lr_candidates)) != len(args.lr_candidates)):
            p.error("Invalid or repeated benchmark settings")
        if (min(args.pretrain_epochs, args.pretrain_batch_size, args.pretrain_patience) <= 0
                or not np.isfinite(args.pretrain_lr) or args.pretrain_lr <= 0):
            p.error("Public pretraining settings must be positive and finite")
        if args.architecture in {"cornet", "both"} and args.min_clean_seconds < 2:
            p.error("CorNET's valid convolutions require --min-clean-seconds at least 2")
        if len(set(args.fine_tune_strategies)) != len(args.fine_tune_strategies):
            p.error("Repeated fine-tuning strategies")
        if args.reuse_pretraining is not None and (args.public_cache is None or args.init_checkpoint is not None):
            p.error("Reusing pretraining requires --public-cache and no --init-checkpoint")
        if "head" in args.fine_tune_strategies and args.public_cache is None and args.init_checkpoint is None:
            p.error("Head-only fine-tuning requires public pretrained initialization")
        with keep_training_awake(args.keep_awake):
            if args.architecture == "both":
                if args.init_checkpoint is not None:
                    p.error("Both architectures need separate public pretraining, not a shared initialization checkpoint")
                run_matched_comparison(args, records, validation_sessions, device)
            else:
                run_benchmark(args, records, validation_sessions, device)
        return
    if args.architecture == "both":
        p.error("--architecture both requires --mode benchmark")
    if (args.tinyppg_package is not None or args.lr_candidates or args.public_cache is not None or
            args.reuse_pretraining is not None or args.fine_tune_strategies != ["full"]):
        p.error("Detector and learning-rate search options require --mode benchmark")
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
            if validation_sessions:
                training = [s for s in subjects if s != subject]
                x_train, y_train = session_partition(records, training, validation_sessions)
                x_val, y_val = session_partition(records, training, validation_sessions, validation=True)
                provenance.update({"train_subjects": training,
                                   "validation_sessions": {s: validation_sessions[s] for s in training},
                                   "train_sessions": {s: sorted(set(records[s]["session"]) - {validation_sessions[s]})
                                                      for s in training}})
            else:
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
                                       for a in sorted(set(activities)) if a != "UNKNOWN"},
                  "activity_labeled_windows": int(np.sum(activities != "UNKNOWN")),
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
                   "spectral_comparator": macro_metrics(results, "spectral_comparator"),
                   "subjects": results, "ecg_reference_requires_trace_review": True,
                   "note": "Watch results are separate from public LOSO; candidate ECG peaks need trace review"})
        print(f"{subject}: {result['raw']}", flush=True)


if __name__ == "__main__":
    main()
