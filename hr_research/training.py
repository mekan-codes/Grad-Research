"""Shared training for full PPG windows and variable-length accepted crops."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import MODEL_VERSION, HeartRateCNN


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
    def __init__(self, windows, targets):
        if not len(windows) or len(windows) != len(targets):
            raise ValueError("Training requires nonempty, aligned PPG windows and targets")
        self.windows = [np.asarray(x, np.float32).reshape(-1) for x in windows]
        self.targets = np.asarray(targets, np.float32)
        if (not np.isfinite(self.targets).all() or
                any(len(x) < 16 or not np.isfinite(x).all() for x in self.windows)):
            raise ValueError("PPG windows and targets must be finite; crops must have at least 16 samples")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return torch.from_numpy(self.windows[index]), float(self.targets[index])


def collate_windows(records):
    windows, targets = zip(*records)
    lengths = torch.tensor([len(x) for x in windows], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(windows, batch_first=True)
    return padded, torch.tensor(targets, dtype=torch.float32), lengths


def predict(model: HeartRateCNN, windows, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            records = [(torch.from_numpy(np.asarray(x, np.float32)), 0.)
                       for x in windows[start:start + batch_size]]
            x, _, lengths = collate_windows(records)
            values.extend(model(x.to(device), lengths.to(device)).cpu().tolist())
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
                       public_only: bool = False) -> HeartRateCNN:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_version") != MODEL_VERSION or checkpoint.get("fs") != fs:
        raise ValueError("Checkpoint architecture/sample rate differs; historical HR weights cannot initialize this model")
    if public_only and checkpoint.get("dataset") != "ppg_dalia":
        raise ValueError("Watch initialization requires a public PPG-DaLiA checkpoint")
    model = HeartRateCNN().to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval()


def fit_hr(x_train, y_train, x_val, y_val, args, device: torch.device, checkpoint: Path,
           initial_checkpoint: Path | None = None, provenance: dict | None = None):
    if min(args.epochs, args.patience, args.batch_size) <= 0 or args.lr <= 0:
        raise ValueError("Epochs, patience, batch size, and learning rate must be positive")
    seed_everything(args.seed)
    model = (load_hr_checkpoint(initial_checkpoint, args.fs, device, public_only=True)
             if initial_checkpoint else HeartRateCNN().to(device))
    dataset = WindowDataset(x_train, y_train)
    WindowDataset(x_val, y_val)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_windows,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, wait, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y, lengths in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(x.to(device), y.to(device), lengths.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite HR training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
        val_mae = metrics(y_val, predict(model, x_val, args.batch_size, device))["mae"]
        row = {"epoch": epoch, "train_loss": total / len(dataset), "val_mae": val_mae}
        history.append(row)
        print(f"HR epoch {epoch}: {row}", flush=True)
        if val_mae < best - 1e-4:
            best, wait = val_mae, 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "model_version": MODEL_VERSION,
                        "fs": args.fs, "dataset": getattr(args, "dataset", "ppg_dalia"),
                        "seed": args.seed, "best_epoch": epoch, "validation_mae": best,
                        "model_source_sha256": sha256_file(Path(__file__).with_name("model.py")),
                        "training_source_sha256": sha256_file(Path(__file__)),
                        "provenance": provenance or {}}, checkpoint)
        else:
            wait += 1
            if wait >= args.patience:
                break
    return load_hr_checkpoint(checkpoint, args.fs, device), history
