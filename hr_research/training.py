"""Shared training for full PPG windows and variable-length accepted crops."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import ARCHITECTURES, QUALITY_MODEL_VERSION, TEMPORAL_MODEL_VERSION, make_hr_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding="utf-8")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return torch.device("cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu")


class WindowDataset(Dataset):
    def __init__(self, windows, targets, quality=None):
        if not len(windows) or len(windows) != len(targets):
            raise ValueError("Training requires nonempty, aligned PPG windows and targets")
        self.windows = [np.asarray(x, np.float32).reshape(-1) for x in windows]
        self.targets = np.asarray(targets, np.float32)
        self.quality = None if quality is None else [np.asarray(q, np.float32).reshape(-1) for q in quality]
        if self.quality is not None and (len(self.quality) != len(self.windows) or any(
                q.shape != x.shape or not np.isfinite(q).all() or np.any((q < 0) | (q > 1))
                for x, q in zip(self.windows, self.quality))):
            raise ValueError("Quality must be finite [0,1] and aligned with every PPG sample")
        if (not np.isfinite(self.targets).all() or
                any(len(x) < 16 or not np.isfinite(x).all() for x in self.windows)):
            raise ValueError("PPG windows and targets must be finite; crops must have at least 16 samples")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        row = (torch.from_numpy(self.windows[index]), float(self.targets[index]))
        return row if self.quality is None else (*row, torch.from_numpy(self.quality[index]))


def collate_windows(records):
    if not records or len(records[0]) not in (2, 3) or any(len(r) != len(records[0]) for r in records):
        raise ValueError("Cannot mix PPG records with and without quality")
    if len(records[0]) == 3 and any(r[0].shape != r[2].shape for r in records):
        raise ValueError("Quality must align with every PPG sample before padding")
    windows, targets = zip(*[r[:2] for r in records])
    lengths = torch.tensor([len(x) for x in windows], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(windows, batch_first=True)
    batch = (padded, torch.tensor(targets, dtype=torch.float32), lengths)
    return batch if len(records[0]) == 2 else (*batch, torch.nn.utils.rnn.pad_sequence(
        [r[2] for r in records], batch_first=True))


def predict(model: torch.nn.Module, windows, batch_size: int, device: torch.device, quality=None) -> np.ndarray:
    if quality is not None and len(quality) != len(windows):
        raise ValueError("Quality windows and PPG windows must align")
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            records = [(torch.from_numpy(np.asarray(x, np.float32)), 0.) for x in windows[start:start + batch_size]]
            if quality is not None:
                records = [(*row, torch.from_numpy(np.asarray(q, np.float32))) for row, q in
                           zip(records, quality[start:start + batch_size])]
            batch = collate_windows(records)
            x, _, lengths = batch[:3]
            extra = {"quality": batch[3].to(device)} if len(batch) == 4 else {}
            values.extend(model(x.to(device), lengths.to(device), **extra).cpu().tolist())
    result = np.asarray(values, np.float64)
    if not np.isfinite(result).all():
        raise ValueError("The HR model produced a nonfinite prediction")
    return result


def metrics(target, predicted) -> dict:
    target, predicted = np.asarray(target, np.float64), np.asarray(predicted, np.float64)
    if target.shape != predicted.shape or not np.isfinite(target).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require aligned, finite targets and predictions")
    if not len(target):
        return {"n": 0, "mae": None, "rmse": None, "bias": None}
    error = predicted - target
    return {"n": len(target), "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "bias": float(error.mean())}


def load_hr_checkpoint(path: Path, fs: int, device: torch.device,
                       public_only: bool = False, expected_version: str | None = None) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("fs") != fs or
            (expected_version is not None and checkpoint.get("model_version") != expected_version)):
        raise ValueError("Checkpoint architecture/sample rate differs; historical HR weights cannot initialize this model")
    if public_only and checkpoint.get("dataset") != "ppg_dalia":
        raise ValueError("Watch initialization requires a public PPG-DaLiA checkpoint")
    model = make_hr_model(checkpoint.get("model_version"), fs).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval()


def fit_hr(x_train, y_train, x_val, y_val, args, device: torch.device, checkpoint: Path,
           initial_checkpoint: Path | None = None, provenance: dict | None = None,
           history_path: Path | None = None, quality_train=None, quality_val=None):
    if min(args.epochs, args.patience, args.batch_size) <= 0 or args.lr <= 0:
        raise ValueError("Epochs, patience, batch size, and learning rate must be positive")
    seed_everything(args.seed)
    if (quality_train is None) != (quality_val is None):
        raise ValueError("Training and validation both need aligned quality inputs")
    if quality_train is not None and getattr(args, "architecture", "compact") != "compact":
        raise ValueError("TinyPPG quality inputs are only supported by the proposed compact model")
    version = QUALITY_MODEL_VERSION if quality_train is not None else ARCHITECTURES[getattr(args, "architecture", "compact")]
    if getattr(args, "hr_backend", "cnn") == "gru":
        if quality_train is not None or getattr(args, "architecture", "compact") != "compact":
            raise ValueError("The temporal compact model uses accepted crops without quality pooling")
        version = TEMPORAL_MODEL_VERSION
    model = (load_hr_checkpoint(initial_checkpoint, args.fs, device, public_only=True,
                                expected_version=version)
             if initial_checkpoint else make_hr_model(version, args.fs).to(device))
    strategy = getattr(args, "fine_tune_strategy", "full")
    if strategy not in {"full", "head"} or (strategy == "head" and initial_checkpoint is None):
        raise ValueError("Head-only fine-tuning requires a public pretrained checkpoint")
    if strategy == "head":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.regressor.parameters():
            parameter.requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    dataset = WindowDataset(x_train, y_train, quality_train)
    WindowDataset(x_val, y_val, quality_val)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_windows,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    best, wait, history = float("inf"), 0, []
    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if strategy == "head":
            # Frozen weights alone do not freeze BatchNorm running statistics or
            # dropout. Keep the complete encoder in inference mode in this arm.
            model.eval()
            model.regressor.train()
        total = 0.0
        for batch in loader:
            x, y, lengths = batch[:3]
            extra = {"quality": batch[3].to(device)} if len(batch) == 4 else {}
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(x.to(device), y.to(device), lengths.to(device), **extra)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite HR training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
        val_mae = metrics(y_val, predict(model, x_val, args.batch_size, device, quality=quality_val))["mae"]
        row = {"epoch": epoch, "train_loss": total / len(dataset), "val_mae": val_mae}
        history.append(row)
        if history_path is not None:
            write_json(history_path, history)
        print(f"HR epoch {epoch}/{args.epochs} | train loss {row['train_loss']:.4f} | "
              f"validation MAE {val_mae:.2f} BPM", flush=True)
        if val_mae < best - 1e-4:
            best, wait = val_mae, 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "model_version": model.model_version,
                        "fs": args.fs, "dataset": getattr(args, "dataset", "ppg_dalia"),
                        "seed": args.seed, "best_epoch": epoch, "validation_mae": best,
                        "fine_tune_strategy": strategy,
                        "trainable_parameters": sum(p.numel() for p in trainable),
                        "model_source_sha256": sha256_file(Path(__file__).with_name("model.py")),
                        "training_source_sha256": sha256_file(Path(__file__)),
                        "provenance": provenance or {}}, checkpoint)
        else:
            wait += 1
            if wait >= args.patience:
                break
    return load_hr_checkpoint(checkpoint, args.fs, device), history
