from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed


class TinyPPGNpyDataset(Dataset):
    def __init__(
        self,
        tinyppg_dir: Path,
        split: str,
        max_samples: int | None = None,
        target_length: int | None = None,
    ) -> None:
        split = split.lower()
        self.x = np.load(tinyppg_dir / "data" / f"X_{split}.npy", mmap_mode="r")
        self.y = np.load(tinyppg_dir / "data" / f"y_seg_{split}.npy", mmap_mode="r")
        self.max_samples = min(int(max_samples), len(self.x)) if max_samples else len(self.x)
        self.target_length = int(target_length) if target_length else None

    def __len__(self) -> int:
        return int(self.max_samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        x = np.asarray(self.x[index], dtype=np.float32)
        y = np.asarray(self.y[index], dtype=np.float32)
        x = ensure_channel_first(x)
        y = ensure_channel_first(y)
        if self.target_length is not None:
            x = resample_channel_first(x, self.target_length, nearest=False)
            y = resample_channel_first(y, self.target_length, nearest=True)
        return {"x": torch.from_numpy(x), "y": torch.from_numpy(y)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/retrain TinyPPG artifact segmentation from local y_seg labels.")
    parser.add_argument("--tinyppg-dir", default="../Tiny-PPG-master", help="TinyPPG source/data folder.")
    parser.add_argument("--output-dir", default="runs/tinyppg_artifact_training", help="Training output folder.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--source-hz", type=float, default=64.0)
    parser.add_argument("--target-hz", type=float, default=25.0)
    parser.add_argument("--window-sec", type=float, default=30.0)
    parser.add_argument("--kernel-sizes", default="31,15,7", help="Comma-separated TinyPPG kernel sizes for target Hz.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--log-every-batches", type=int, default=10, help="Print progress every N batches.")
    parser.add_argument(
        "--target-length",
        type=int,
        default=None,
        help="Optional resampled window length. Use 750 for 30 seconds at 25 Hz.",
    )
    parser.add_argument("--resume", default=None, help="Optional state_dict checkpoint to resume/load.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(int(args.seed))
    tinyppg_dir = resolve_path(args.tinyppg_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.target_length is None:
        args.target_length = int(round(float(args.target_hz) * float(args.window_sec)))
    model_kwargs = {"kernel_sizes": parse_kernel_sizes(args.kernel_sizes)}

    device = choose_device(args.device)
    model = load_model(tinyppg_dir, model_kwargs=model_kwargs).to(device)
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    start_epoch = 1
    if args.resume:
        resume_state = torch.load(resolve_path(args.resume), map_location=device, weights_only=False)
        if isinstance(resume_state, dict) and "model_kwargs" in resume_state:
            resume_kwargs = dict(resume_state.get("model_kwargs") or {})
            if resume_kwargs != model_kwargs:
                print(f"WARNING: resume checkpoint model_kwargs {resume_kwargs} differ from requested {model_kwargs}")
        if isinstance(resume_state, dict):
            history = list(resume_state.get("history", []))
            start_epoch = int(resume_state.get("epoch", 0)) + 1
            best_f1 = max(
                [float(row.get("val", {}).get("f1", -1.0)) for row in history]
                + [float(resume_state.get("val_metrics", {}).get("f1", -1.0))]
            )
        state_dict = resume_state["model_state_dict"] if isinstance(resume_state, dict) and "model_state_dict" in resume_state else resume_state
        model.load_state_dict(state_dict)
        print(f"[tinyppg] resumed from {args.resume} at epoch {start_epoch:03d}", flush=True)

    train_dataset = TinyPPGNpyDataset(
        tinyppg_dir,
        "train",
        max_samples=args.max_train_samples,
        target_length=args.target_length,
    )
    val_dataset = TinyPPGNpyDataset(
        tinyppg_dir,
        "val",
        max_samples=args.max_val_samples,
        target_length=args.target_length,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.BCELoss()
    best_path = output_dir / "best_tinyppg_artifact_detector.pth"
    last_path = output_dir / "last_tinyppg_artifact_detector.pth"

    if start_epoch > int(args.epochs):
        print(f"[tinyppg] checkpoint is already at epoch {start_epoch - 1}; requested total epochs={args.epochs}", flush=True)

    for epoch in range(start_epoch, int(args.epochs) + 1):
        print(f"[tinyppg] starting epoch {epoch:03d}/{args.epochs:03d}", flush=True)
        train_metrics = run_epoch(
            model,
            train_loader,
            device=device,
            loss_fn=loss_fn,
            optimizer=optimizer,
            threshold=float(args.threshold),
            max_batches=args.max_train_batches,
            phase="train",
            epoch=epoch,
            total_epochs=int(args.epochs),
            log_every_batches=int(args.log_every_batches),
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device=device,
            loss_fn=loss_fn,
            optimizer=None,
            threshold=float(args.threshold),
            max_batches=args.max_val_batches,
            phase="val",
            epoch=epoch,
            total_epochs=int(args.epochs),
            log_every_batches=int(args.log_every_batches),
        )
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        print(
            f"[tinyppg] epoch {epoch:03d}/{args.epochs:03d} | "
            f"train loss {train_metrics['loss']:.4f} f1 {train_metrics['f1']:.3f} | "
            f"val loss {val_metrics['loss']:.4f} f1 {val_metrics['f1']:.3f} "
            f"iou {val_metrics['iou']:.3f}",
            flush=True,
        )

        payload = {
            "model_type": "tinyppg_artifact_detector",
            "model_state_dict": model.state_dict(),
            "model_kwargs": model_kwargs,
            "architecture_metadata": {
                "source_hz": float(args.source_hz),
                "target_hz": float(args.target_hz),
                "window_sec": float(args.window_sec),
                "source_length": int(round(float(args.source_hz) * float(args.window_sec))),
                "target_length": int(args.target_length),
                "kernel_sizes": model_kwargs["kernel_sizes"],
            },
            "epoch": epoch,
            "history": history,
            "args": vars(args),
            "val_metrics": val_metrics,
            "best_f1": best_f1,
        }
        torch.save(payload, last_path)
        if val_metrics["f1"] > best_f1:
            best_f1 = float(val_metrics["f1"])
            payload["best_f1"] = best_f1
            torch.save(payload, best_path)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {best_path}")
    print("Use the full .pth checkpoint above for pipeline use; it contains architecture metadata.")
    return 0


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    threshold: float,
    max_batches: int | None,
    phase: str = "train",
    epoch: int | None = None,
    total_epochs: int | None = None,
    log_every_batches: int = 0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = MetricTotals()
    max_batches_to_run = min(len(loader), int(max_batches)) if max_batches is not None else len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        if max_batches is not None and batch_index > int(max_batches):
            break
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        output = model(x)
        pred = output["seg"] if isinstance(output, dict) else output
        if pred.shape[-1] != y.shape[-1]:
            pred = torch.nn.functional.interpolate(pred, size=y.shape[-1], mode="linear", align_corners=False)
        loss = loss_fn(pred, y)
        if training:
            loss.backward()
            optimizer.step()
        totals.update(loss.detach(), pred.detach(), y.detach(), threshold)
        if log_every_batches > 0 and (batch_index == 1 or batch_index % log_every_batches == 0 or batch_index == max_batches_to_run):
            prefix = "[tinyppg]"
            epoch_text = f" epoch {epoch:03d}/{total_epochs:03d}" if epoch is not None and total_epochs is not None else ""
            print(
                f"{prefix}{epoch_text} {phase} batch {batch_index}/{max_batches_to_run} "
                f"loss {float(loss.detach().cpu()):.4f}",
                flush=True,
            )
    return totals.finalize()


class MetricTotals:
    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.batches = 0
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

    def update(self, loss: torch.Tensor, pred: torch.Tensor, target: torch.Tensor, threshold: float) -> None:
        predicted = pred >= threshold
        truth = target >= 0.5
        self.loss_sum += float(loss.item())
        self.batches += 1
        self.tp += int((predicted & truth).sum().item())
        self.fp += int((predicted & ~truth).sum().item())
        self.tn += int((~predicted & ~truth).sum().item())
        self.fn += int((~predicted & truth).sum().item())

    def finalize(self) -> dict[str, float]:
        eps = 1e-8
        total = self.tp + self.fp + self.tn + self.fn
        precision = self.tp / max(eps, self.tp + self.fp)
        recall = self.tp / max(eps, self.tp + self.fn)
        f1 = 2.0 * precision * recall / max(eps, precision + recall)
        iou = self.tp / max(eps, self.tp + self.fp + self.fn)
        return {
            "loss": self.loss_sum / max(1, self.batches),
            "accuracy": (self.tp + self.tn) / max(1, total),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "clean_wrongly_cut_rate": self.fp / max(eps, self.fp + self.tn),
            "artifact_wrongly_kept_rate": self.fn / max(eps, self.tp + self.fn),
            "artifact_percent_true": 100.0 * (self.tp + self.fn) / max(1, total),
            "artifact_percent_predicted": 100.0 * (self.tp + self.fp) / max(1, total),
            "batches": float(self.batches),
        }


def ensure_channel_first(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim == 2 and arr.shape[-1] == 1:
        return arr.T
    if arr.ndim == 2 and arr.shape[0] == 1:
        return arr
    raise ValueError(f"Expected [T], [T,1], or [1,T], got {arr.shape}")


def resample_channel_first(array: np.ndarray, target_length: int, nearest: bool) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.shape[-1] == int(target_length):
        return arr
    old_x = np.linspace(0.0, 1.0, arr.shape[-1], dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, int(target_length), dtype=np.float32)
    if nearest:
        indices = np.clip(np.round(new_x * (arr.shape[-1] - 1)).astype(int), 0, arr.shape[-1] - 1)
        return arr[:, indices].astype(np.float32, copy=False)
    rows = [np.interp(new_x, old_x, channel).astype(np.float32) for channel in arr]
    return np.stack(rows, axis=0)


def load_model(tinyppg_dir: Path, model_kwargs: dict[str, Any] | None = None) -> nn.Module:
    model_file = tinyppg_dir / "model.py"
    spec = importlib.util.spec_from_file_location("_tinyppg_training_model", model_file)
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
    return module.Model(**(model_kwargs or {}))


def parse_kernel_sizes(value: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    sizes = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if len(sizes) != 3:
        raise ValueError("--kernel-sizes must contain exactly three integers, e.g. 31,15,7")
    return sizes


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


if __name__ == "__main__":
    raise SystemExit(main())
