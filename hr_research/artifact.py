from __future__ import annotations

import json
import importlib.util
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import FS, WINDOW_SAMPLES


class ArtifactNet(nn.Module):
    """Adapter for a separately supplied, cited TinyPPG implementation."""

    def __init__(self, model_file: Path, kernel_sizes: tuple[int, int, int] = (80, 40, 20)):
        super().__init__()
        if not model_file.is_file():
            raise FileNotFoundError(f"TinyPPG source missing: {model_file}")
        spec = importlib.util.spec_from_file_location("research_tinyppg", model_file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load TinyPPG architecture: {model_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.net = module.Model(filter_size=32, kernel_sizes=list(kernel_sizes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None, :]
        probability = self.net(x)["seg"].squeeze(1)
        if probability.shape[-1] != x.shape[-1]:
            # Some 25 Hz kernel configurations return 744 values for a
            # 750-sample input. Define a sample-aligned mask before cropping.
            probability = F.interpolate(probability[:, None], size=x.shape[-1],
                                        mode="linear", align_corners=False).squeeze(1)
        # Original TinyPPG returns sigmoid probabilities; this wrapper exposes
        # logits so training and inference use a numerically stable loss path.
        return torch.logit(probability.clamp(1e-6, 1-1e-6))


def load_annotations(directory: Path, subjects: list[str]) -> tuple[np.ndarray, np.ndarray]:
    signals, masks = [], []
    for subject in subjects:
        path = directory / f"{subject}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing subject-provenanced artifact labels: {path}")
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["x"], np.float32)
            mask = np.asarray(data["artifact_mask"], np.float32)
            subject_id = str(data["subject_id"].item()) if "subject_id" in data else None
            sampling_rate = int(data["fs"].item()) if "fs" in data else None
        if subject_id != subject or sampling_rate != FS:
            raise ValueError(f"{path}: subject_id must be {subject} and fs must be {FS}")
        if x.ndim != 2 or x.shape[1] != WINDOW_SAMPLES or x.shape != mask.shape:
            raise ValueError(f"{path}: expected x and artifact_mask shaped [windows, 1920]")
        if not np.isfinite(x).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{path}: invalid signal or binary artifact mask")
        signals.append(x)
        masks.append(mask)
    return np.concatenate(signals), np.concatenate(masks)


def train_detector(annotation_dir: Path, train_subjects: list[str], val_subject: str,
                   output: Path, epochs: int, batch_size: int, device: torch.device,
                   seed: int, model_file: Path) -> dict:
    if val_subject in train_subjects or not train_subjects:
        raise ValueError("Artifact train and validation subjects must be disjoint")
    x_train, m_train = load_annotations(annotation_dir, train_subjects)
    x_val, m_val = load_annotations(annotation_dir, [val_subject])
    model = ArtifactNet(model_file).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(m_train)),
                        batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val), torch.from_numpy(m_val)),
                            batch_size=batch_size)
    best = float("inf")
    wait = 0
    history = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(x)
        model.eval()
        val_sum = 0.0
        with torch.inference_mode():
            for x, y in val_loader:
                loss = loss_fn(model(x.to(device)), y.to(device))
                val_sum += float(loss) * len(x)
        row = {"epoch": epoch, "train_loss": train_sum/len(x_train),
               "val_loss": val_sum/len(x_val)}
        history.append(row)
        print(f"artifact epoch {epoch}: {row}", flush=True)
        if row["val_loss"] < best - 1e-5:
            best, wait = row["val_loss"], 0
            torch.save({"model_state": model.state_dict(), "fs": FS,
                        "train_subjects": train_subjects, "val_subject": val_subject,
                        "tinyppg_source_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                        "annotation_dir": str(annotation_dir.resolve()),
                        "best_epoch": epoch}, output)
        else:
            wait += 1
            if wait >= 6:
                break
    (output.parent / "artifact_history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_loss": best, "best_epoch": min(history, key=lambda row: row["val_loss"])["epoch"]}


def load_detector(path: Path, test_subject: str, device: torch.device,
                  model_file: Path) -> ArtifactNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("fs") != FS:
        raise ValueError(f"{path}: detector must be trained at {FS} Hz")
    train = checkpoint.get("train_subjects")
    val = checkpoint.get("val_subject")
    if not isinstance(train, list) or not isinstance(val, str):
        raise ValueError(f"{path}: missing subject provenance")
    if test_subject in set(train + [val]):
        raise ValueError(f"{path}: held-out {test_subject} leaked into detector training/validation")
    if checkpoint.get("tinyppg_source_sha256") != hashlib.sha256(model_file.read_bytes()).hexdigest():
        raise ValueError(f"{path}: TinyPPG source does not match the checkpoint")
    model = ArtifactNet(model_file).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model


def load_external_detector(path: Path, model_file: Path, fs: int,
                           device: torch.device) -> ArtifactNet:
    """Load cited TinyPPG weights for external-domain evaluation only.

    This loader does not assert subject-disjoint provenance. Never use it for
    PPG-DaLiA LOSO unless training subjects are independently documented.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        metadata = state.get("architecture_metadata", {})
        if int(metadata.get("target_hz", -1)) != fs:
            raise ValueError(f"TinyPPG checkpoint targets {metadata.get('target_hz')} Hz, expected {fs}")
        kernel_sizes = tuple(int(k) for k in state.get("model_kwargs", {}).get("kernel_sizes", (80, 40, 20)))
        weights = state["model_state_dict"]
    elif fs == 64 and isinstance(state, dict):
        kernel_sizes = (80, 40, 20)
        weights = state
    else:
        raise ValueError("Raw upstream TinyPPG weights have no 25 Hz configuration metadata")
    model = ArtifactNet(model_file, kernel_sizes).to(device)
    model.net.load_state_dict(weights, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def longest_clean_crop(x: np.ndarray, artifact_probability: np.ndarray,
                       threshold: float, min_seconds: int, fs: int = FS) -> np.ndarray | None:
    clean = np.asarray(artifact_probability) < threshold
    edges = np.flatnonzero(np.diff(np.r_[False, clean, False]))
    if not len(edges):
        return None
    lengths = edges[1::2] - edges[::2]
    best = int(np.argmax(lengths))
    if lengths[best] < min_seconds * fs:
        return None
    return x[edges[2*best]:edges[2*best+1]]


def detector_probabilities(model: ArtifactNet, x: np.ndarray, device: torch.device,
                           batch_size: int) -> np.ndarray:
    batches = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            logits = model(torch.from_numpy(x[start:start+batch_size]).to(device))
            batches.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(batches)
