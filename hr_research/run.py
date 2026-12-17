"""Paper-aligned public experiment: prepare, detector-first framework, or raw control."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .artifact import (accepted_crops, calibrate_detector, detector_probabilities,
                       load_annotations, load_detector, segmentation_metrics, train_detector)
from .data import (PREPROCESSING_VERSION, SUBJECTS, archive_subjects,
                   load_subject, prepare_subject)
from .model import MODEL_VERSION, spectral_baseline
from .training import (device_for, fit_hr, metrics, predict, seed_everything,
                       sha256_file, write_json)

ROOT = Path(__file__).resolve().parents[1]
REPORT_SHA256 = "925b0f971db2336142fdd680dc03fec042d14c58914b920f72cadce10d63993e"


def cache_for(fs: int) -> Path:
    return ROOT / "data" / f"cache{fs}"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compact PPG HR research aligned with the midterm report")
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Prepare versioned subject caches from the raw PPG-DaLiA archive")
    prep.add_argument("--archive", type=Path, required=True)
    prep.add_argument("--cache", type=Path)
    prep.add_argument("--fs", type=int, choices=(25, 64), default=64)
    prep.add_argument("--subjects", default=",".join(SUBJECTS))
    prep.add_argument("--force", action="store_true")
    run = sub.add_parser("loso", help="Train/evaluate subject-disjoint public-data folds")
    run.add_argument("--experiment", choices=("framework", "raw"), default="framework",
                     help="framework: detector first, then accepted-crop HR training; raw: preliminary control")
    run.add_argument("--cache", type=Path)
    run.add_argument("--fs", type=int, choices=(25, 64), default=64)
    run.add_argument("--output", type=Path,
                     default=ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S"))
    run.add_argument("--folds", default=",".join(SUBJECTS))
    run.add_argument("--epochs", type=int, default=40)
    run.add_argument("--patience", type=int, default=6)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--lr", type=float, default=1e-3)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--threads", type=int, default=2)
    run.add_argument("--development", action="store_true", help="Explicitly mark a development run, even if uncapped")
    run.add_argument("--max-train-windows", type=int, help="Development-only HR training cap")
    run.add_argument("--max-eval-windows", type=int, help="Development-only validation/test cap")
    run.add_argument("--artifact-annotations", type=Path,
                     help="S1-S15 artifact masks and annotation_manifest.json with source/review provenance")
    run.add_argument("--tinyppg-model-file", type=Path, help="Separately attributed author TinyPPG model.py")
    run.add_argument("--artifact-epochs", type=int, default=30)
    run.add_argument("--artifact-lr", type=float, default=1e-3)
    run.add_argument("--artifact-batch-size", type=int, default=16)
    run.add_argument("--min-validation-coverage", type=float, default=0.5,
                     help="Predeclared acceptance constraint; justify it before confirmatory runs")
    return p


def chosen_subjects(value: str) -> list[str]:
    subjects = [s.strip().upper() for s in value.split(",") if s.strip()]
    if not subjects or len(subjects) != len(set(subjects)) or not set(subjects) <= set(SUBJECTS):
        raise ValueError(f"Invalid subject list: {value}")
    return subjects


def prepare(args) -> None:
    args.cache = args.cache or cache_for(args.fs)
    members = archive_subjects(args.archive)
    requested = chosen_subjects(args.subjects)
    if set(requested) - set(members):
        raise ValueError(f"Archive lacks subjects: {set(requested) - set(members)}")
    archive_hash = sha256_file(args.archive)
    manifest_path = args.cache / "prepare_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if previous and previous.get("archive_sha256") != archive_hash:
        raise ValueError("Cache belongs to a different archive; select a new cache directory")
    rows = {row["subject"]: row for row in previous.get("subjects", [])}
    for subject in requested:
        output = args.cache / f"{subject}.npz"
        if output.exists() and not args.force:
            load_subject(output, expected_fs=args.fs)
            with np.load(output, allow_pickle=False) as cached:
                if str(cached["archive_sha256"].item()) != archive_hash:
                    raise ValueError(f"{subject}: archive fingerprint differs")
            if subject not in rows:
                raise ValueError("Cache manifest missing; rebuild with --force")
            print(f"{subject}: verified cache", flush=True)
        else:
            rows[subject] = prepare_subject(args.archive, members[subject], output,
                                            fs=args.fs, archive_sha256=archive_hash)
            print(rows[subject], flush=True)
        rows[subject]["cache_sha256"] = sha256_file(output)
        write_json(manifest_path, {"archive": str(args.archive.resolve()), "archive_sha256": archive_hash,
                                  "preprocessing_version": PREPROCESSING_VERSION, "fs": args.fs,
                                  "subjects": list(rows.values())})


def holdout_split(test_subject: str) -> tuple[list[str], str]:
    validation = SUBJECTS[(SUBJECTS.index(test_subject) + 1) % len(SUBJECTS)]
    return [s for s in SUBJECTS if s not in (test_subject, validation)], validation


def combine(cache: Path, subjects: list[str], fs: int = 64):
    records = [load_subject(cache / f"{s}.npz", expected_fs=fs) for s in subjects]
    return np.concatenate([r[0] for r in records]), np.concatenate([r[1] for r in records])


def verify_annotation_alignment(annotation_dir: Path, cache: Path) -> dict:
    manifest_path = annotation_dir / "annotation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Artifact masks need annotation_manifest.json; subject names alone do not establish provenance")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("fs") != 64 or manifest.get("mask_polarity") != "1=artifact" or
            manifest.get("preprocessing_version") != PREPROCESSING_VERSION or
            not manifest.get("annotation_source") or not manifest.get("labeling_method") or
            manifest.get("alignment_reviewed") is not True):
        raise ValueError("Artifact provenance must identify source, labeling method, reviewed alignment, rate and mask polarity")
    hashes = manifest.get("subject_sha256", {})
    for subject in SUBJECTS:
        path = annotation_dir / f"{subject}.npz"
        if not path.is_file() or hashes.get(subject) != sha256_file(path):
            raise ValueError(f"{subject}: missing or changed artifact annotation file")
        prepared, _, starts = load_subject(cache / f"{subject}.npz", expected_fs=64)
        with np.load(path, allow_pickle=False) as data:
            annotated = np.asarray(data["x"], np.float32)
            mask = np.asarray(data["artifact_mask"])
            subject_id = str(data["subject_id"].item())
            fs = int(data["fs"].item())
            annotation_starts = data["start_s"] if "start_s" in data else None
        if subject_id != subject or fs != 64:
            raise ValueError(f"{subject}: artifact annotations have wrong subject or sample rate")
        if (annotated.ndim != 2 or annotated.shape[1] != 1920 or not len(annotated) or
                mask.shape != annotated.shape):
            raise ValueError(f"{subject}: annotations need nonempty 1,920-sample windows and matching masks")
        if (annotation_starts is None or annotation_starts.shape != (len(annotated),) or
                not np.isfinite(annotation_starts).all() or np.any(np.diff(annotation_starts) <= 0)):
            raise ValueError(f"{subject}: artifact window timestamps differ")
        indices = np.searchsorted(starts, annotation_starts)
        if np.any(indices >= len(starts)) or not np.array_equal(starts[indices], annotation_starts):
            raise ValueError(f"{subject}: artifact timestamps do not identify prepared windows")
        if not np.array_equal(annotated, prepared[indices]):
            raise ValueError(f"{subject}: artifact and HR windows differ; shared input contract failed")
        if not np.isfinite(annotated).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{subject}: annotation data must be finite with binary artifact masks")
    return manifest


def cap_windows(x, y, count: int | None, seed: int):
    indices = np.arange(len(x))
    if count is not None:
        if count <= 0:
            raise ValueError("Window caps must be positive")
        if len(x) > count:
            indices = np.sort(np.random.default_rng(seed).choice(len(x), count, replace=False))
    return x[indices], y[indices], indices


def cleaned_predictions(model, x, probabilities, threshold, min_seconds, device, fs=64, batch_size=64):
    crops, indices, bounds = accepted_crops(x, probabilities, threshold, min_seconds, fs)
    result = np.full(len(x), np.nan)
    result[indices] = predict(model, crops, batch_size, device)
    return result, indices, bounds


def macro_metrics(rows: list[dict], key: str) -> dict:
    eligible = [row[key] for row in rows if row[key]["n"]]
    result = {"subjects_with_predictions": len(eligible), "subjects_total": len(rows)}
    for metric in ("mae", "rmse", "bias"):
        values = [row[metric] for row in eligible]
        result[f"subject_mean_{metric}"] = float(np.mean(values)) if values else None
        result[f"subject_std_{metric}"] = float(np.std(values)) if values else None
    return result


def run_fold(test_subject: str, args, device: torch.device) -> dict:
    train_subjects, val_subject = holdout_split(test_subject)
    print(f"[{test_subject}] validation subject: {val_subject}; "
          f"training subjects: {','.join(train_subjects)}", flush=True)
    fold = args.output / f"fold_{test_subject}"
    fold.mkdir(parents=True, exist_ok=False)
    x_train, y_train = combine(args.cache, train_subjects, args.fs)
    x_val, y_val = combine(args.cache, [val_subject], args.fs)
    x_test, y_test = combine(args.cache, [test_subject], args.fs)
    x_train, y_train, _ = cap_windows(x_train, y_train, args.max_train_windows, args.seed)
    x_val, y_val, _ = cap_windows(x_val, y_val, args.max_eval_windows, args.seed + 1)
    x_test, y_test, test_indices = cap_windows(x_test, y_test, args.max_eval_windows, args.seed + 2)
    provenance = {"train_subjects": train_subjects, "validation_subject": val_subject,
                  "test_subject": test_subject, "experiment": args.experiment,
                  "preprocessing_version": PREPROCESSING_VERSION,
                  "target": "unchanged 30-second window ECG-label median"}
    detector, selected = None, None
    train_input, train_target, val_input, val_target = x_train, y_train, x_val, y_val
    if args.experiment == "framework":
        # All detector fitting/calibration precedes HR fitting. Held-out data is not used here.
        detector_path = fold / "artifact_best.pt"
        print(f"[{test_subject}] Stage 1: train TinyPPG", flush=True)
        train_detector(args.artifact_annotations, train_subjects, val_subject, detector_path,
                       args.artifact_epochs, args.artifact_batch_size, device, args.seed,
                       args.tinyppg_model_file, getattr(args, "artifact_lr", 1e-3))
        detector = load_detector(detector_path, test_subject, device, args.tinyppg_model_file)
        annotated_val, masks_val = load_annotations(args.artifact_annotations, [val_subject])
        annotation_probabilities = detector_probabilities(detector, annotated_val, device, args.batch_size)
        val_probabilities = detector_probabilities(detector, x_val, device, args.batch_size)
        calibration = calibrate_detector(annotated_val, masks_val, annotation_probabilities,
                                         args.min_validation_coverage, args.fs)
        calibration["scope"] = "reviewed annotated validation windows; HR validation uses eligible accepted windows"
        write_json(fold / "artifact_calibration.json", calibration)
        selected = calibration["selected"]
        print(f"[{test_subject}] Validation selected threshold={selected['threshold']}, "
              f"minimum clean duration={selected['min_clean_seconds']} seconds", flush=True)
        train_probabilities = detector_probabilities(detector, x_train, device, args.batch_size)
        train_input, train_indices, _ = accepted_crops(x_train, train_probabilities,
                                                     selected["threshold"], selected["min_clean_seconds"], args.fs)
        val_input, accepted_val, _ = accepted_crops(x_val, val_probabilities,
                                                  selected["threshold"], selected["min_clean_seconds"], args.fs)
        train_target, val_target = y_train[train_indices], y_val[accepted_val]
        provenance.update({"acceptance": selected, "detector_checkpoint_sha256": sha256_file(detector_path),
                           "detector_frozen_before_hr": all(not p.requires_grad for p in detector.parameters())})
        if not provenance["detector_frozen_before_hr"]:
            raise ValueError("TinyPPG must be frozen before HR training")
    print(f"[{test_subject}] Stage 2: train HR; {len(train_input)} training windows/crops, "
          f"{len(val_input)} validation windows/crops", flush=True)
    model, _ = fit_hr(train_input, train_target, val_input, val_target, args, device,
                      fold / "hr_best.pt", provenance=provenance,
                      history_path=fold / "hr_history.json")
    # Warm up, then time completed device work; timing includes batch collation/transfers.
    predict(model, x_test[:min(len(x_test), args.batch_size)], args.batch_size, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    raw = predict(model, x_test, args.batch_size, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    raw_ms = (time.perf_counter() - started) * 1000 / len(x_test)
    spectral = np.asarray([spectral_baseline(x, args.fs) for x in x_test])
    row = {**provenance, "train_windows_eligible": len(x_train), "train_windows_used": len(train_input),
           "validation_windows_eligible": len(x_val), "validation_windows_used": len(val_input),
           "test_windows": len(x_test), "raw": metrics(y_test, raw),
           "spectral_comparator": metrics(y_test, spectral), "model_version": MODEL_VERSION,
           "hr_parameters": sum(p.numel() for p in model.parameters()),
           "raw_inference_ms_per_window": raw_ms,
           "status": "development" if args.development or args.max_train_windows or args.max_eval_windows else "complete"}
    cleaned = np.full(len(x_test), np.nan)
    crop_bounds = {}
    if detector is not None:
        started = time.perf_counter()
        probabilities = detector_probabilities(detector, x_test, device, args.batch_size)
        cleaned, accepted, bounds = cleaned_predictions(model, x_test, probabilities,
            selected["threshold"], selected["min_clean_seconds"], device, args.fs, args.batch_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        framework_ms = (time.perf_counter() - started) * 1000 / len(x_test)
        annotated_test, masks_test = load_annotations(args.artifact_annotations, [test_subject])
        annotation_test_probabilities = detector_probabilities(detector, annotated_test, device, args.batch_size)
        row.update({"raw_on_accepted": metrics(y_test[accepted], raw[accepted]),
                    "cleaned_on_accepted": metrics(y_test[accepted], cleaned[accepted]),
                    "coverage": len(accepted) / len(x_test), "accepted": len(accepted),
                    "rejected": len(x_test) - len(accepted),
                    "retained_sample_fraction": sum(right-left for left, right in bounds) / x_test.size,
                    "segmentation": segmentation_metrics(masks_test, annotation_test_probabilities, selected["threshold"]),
                    "segmentation_annotated_windows": len(annotated_test),
                    "segmentation_scope": "reviewed annotated held-out windows; HR/coverage use all eligible test windows",
                    "detector_parameters": sum(p.numel() for p in detector.parameters()),
                    "framework_inference_ms_per_window": framework_ms})
        crop_bounds = dict(zip(accepted.tolist(), bounds))
    _, _, starts = load_subject(args.cache / f"{test_subject}.npz", args.fs)
    predictions = []
    for i, (target, estimate, comparator) in enumerate(zip(y_test, raw, spectral)):
        left, right = crop_bounds.get(i, (None, None))
        predictions.append({"subject": test_subject, "window_index": int(test_indices[i]),
                            "window_start_s": float(starts[test_indices[i]]), "target_bpm": float(target),
                            "raw_bpm": float(estimate), "spectral_bpm": float(comparator),
                            "accepted": i in crop_bounds, "cleaned_bpm": float(cleaned[i]) if i in crop_bounds else "",
                            "crop_start_s": left / args.fs if left is not None else "",
                            "crop_end_s": right / args.fs if right is not None else ""})
    with (fold / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)
    write_json(fold / "metrics.json", row)
    return row


def loso(args) -> None:
    args.cache = args.cache or cache_for(args.fs)
    if min(args.epochs, args.patience, args.batch_size, args.threads) <= 0 or args.lr <= 0:
        raise ValueError("Training settings must be positive")
    if args.experiment == "framework":
        if args.fs != 64:
            raise ValueError("The primary framework requires native 64 Hz subject masks; 25 Hz is a separate transfer study")
        if args.artifact_annotations is None or args.tinyppg_model_file is None:
            raise ValueError("Framework requires reviewed subject artifact masks and cited TinyPPG source; use --experiment raw for the preliminary CNN control")
        if not args.tinyppg_model_file.is_file():
            raise FileNotFoundError("TinyPPG author source file is missing")
    elif args.artifact_annotations or args.tinyppg_model_file:
        raise ValueError("Artifact options require --experiment framework")
    folds = chosen_subjects(args.folds)
    cache_hashes = {}
    archive_hashes = set()
    for subject in SUBJECTS:
        path = args.cache / f"{subject}.npz"
        load_subject(path, args.fs)
        cache_hashes[subject] = sha256_file(path)
        with np.load(path, allow_pickle=False) as data:
            archive_hashes.add(str(data["archive_sha256"].item()))
    if len(archive_hashes) != 1:
        raise ValueError("Subject caches must have a shared source archive fingerprint")
    annotations = verify_annotation_alignment(args.artifact_annotations, args.cache) if args.experiment == "framework" else None
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {**vars(args), "model_version": MODEL_VERSION,
        "report_sha256": REPORT_SHA256, "torch": str(torch.__version__), "numpy": np.__version__,
        "device_resolved": str(device), "archive_sha256": next(iter(archive_hashes)),
        "cache_sha256": cache_hashes, "annotation_provenance": annotations,
        "source_sha256": {p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")},
        "tinyppg_source_sha256": sha256_file(args.tinyppg_model_file) if args.tinyppg_model_file else None})
    rows = []
    for subject in folds:
        print(f"Starting held-out {subject}: {args.experiment}", flush=True)
        rows.append(run_fold(subject, args, device))
        # Partial runs retain a truthful, recoverable summary after each completed fold.
        complete = len(rows) == len(SUBJECTS) and all(r["status"] == "complete" for r in rows)
        summary = {"experiment": args.experiment, "folds_completed": len(rows), "folds_expected": len(folds),
                   "all_15_folds_complete": complete, "framework_complete": complete and args.experiment == "framework",
                   "raw": macro_metrics(rows, "raw"), "spectral_comparator": macro_metrics(rows, "spectral_comparator"),
                   "folds": rows}
        if args.experiment == "framework":
            summary.update({"raw_on_accepted": macro_metrics(rows, "raw_on_accepted"),
                            "cleaned_on_accepted": macro_metrics(rows, "cleaned_on_accepted"),
                            "subject_mean_coverage": float(np.mean([r["coverage"] for r in rows]))})
        write_json(args.output / "summary.json", summary)
        print(f"{subject}: {rows[-1]['raw']} framework_complete={summary['framework_complete']}", flush=True)
    print(f"Saved {args.output / 'summary.json'}", flush=True)


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            loso(args)
    except (ValueError, FileNotFoundError) as error:
        cli.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
