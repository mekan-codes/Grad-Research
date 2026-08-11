from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_tinyppg_artifact_detector import TinyPPGNpyDataset, choose_device, load_model, resolve_path, run_epoch
from src.artifact.tinyppg_wrapper import extract_model_kwargs, extract_state_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TinyPPG artifact segmentation against y_seg labels.")
    parser.add_argument("--tinyppg-dir", default="../Tiny-PPG-master")
    parser.add_argument("--checkpoint", default="models/tinyppg/artifact_training/best_tinyppg_artifact_detector.pth")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", default="0.3,0.5,0.7,0.9,0.95,0.98,0.995")
    parser.add_argument("--max-clean-wrongly-cut-rate", type=float, default=0.15)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument(
        "--target-length",
        type=int,
        default=750,
        help="Optional resampled window length. Use 750 for 30 seconds at 25 Hz.",
    )
    parser.add_argument("--output", default="runs/tinyppg_artifact_eval/metrics.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tinyppg_dir = resolve_path(args.tinyppg_dir)
    checkpoint = resolve_path(args.checkpoint)
    device = choose_device(args.device)
    model = load_model_with_state(tinyppg_dir, checkpoint, device)
    dataset = TinyPPGNpyDataset(tinyppg_dir, args.split, target_length=args.target_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    thresholds = parse_thresholds(args.thresholds) or [float(args.threshold)]
    threshold_rows = []
    for threshold in thresholds:
        metrics = run_epoch(
            model,
            loader,
            device=device,
            loss_fn=torch.nn.BCELoss(),
            optimizer=None,
            threshold=float(threshold),
            max_batches=args.max_batches,
        )
        threshold_rows.append({"threshold": float(threshold), "metrics": metrics})
    safe_rows = [
        row for row in threshold_rows
        if float(row["metrics"].get("clean_wrongly_cut_rate", 1.0)) <= float(args.max_clean_wrongly_cut_rate)
    ]
    selected = max(safe_rows or threshold_rows, key=lambda row: float(row["metrics"].get("f1", -1.0)))
    payload = {
        "tinyppg_dir": str(tinyppg_dir),
        "checkpoint": str(checkpoint),
        "split": args.split,
        "selected_threshold": selected["threshold"],
        "safe_threshold_found": bool(safe_rows),
        "max_clean_wrongly_cut_rate": float(args.max_clean_wrongly_cut_rate),
        "target_length": args.target_length,
        "metrics": selected["metrics"],
        "thresholds": threshold_rows,
    }
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {output}")
    print(json.dumps({"selected_threshold": selected["threshold"], "metrics": selected["metrics"]}, indent=2))
    return 0


def load_model_with_state(tinyppg_dir: Path, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    model_file = tinyppg_dir / "model.py"
    spec = importlib.util.spec_from_file_location("_tinyppg_eval_model", model_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import TinyPPG model from {model_file}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(tinyppg_dir))
    try:
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(tinyppg_dir))
        except ValueError:
            pass
    state = torch.load(checkpoint, map_location=device)
    model = load_model(tinyppg_dir, model_kwargs=extract_model_kwargs(state))
    model.load_state_dict(extract_state_dict(state))
    model.to(device)
    model.eval()
    return model


def parse_thresholds(value: str) -> list[float]:
    return [float(part.strip()) for part in str(value).split(",") if part.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
