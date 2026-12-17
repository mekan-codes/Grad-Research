from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import FS, WINDOW_SAMPLES
from .training import seed_everything, sha256_file, write_json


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
        if not torch.isfinite(probability).all() or torch.any((probability < 0) | (probability > 1)):
            raise ValueError("TinyPPG must return finite sigmoid segmentation probabilities")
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
                   seed: int, model_file: Path, lr: float = 1e-3) -> dict:
    if val_subject in train_subjects or not train_subjects:
        raise ValueError("Artifact train and validation subjects must be disjoint")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Artifact epochs and batch size must be positive")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("Artifact learning rate must be finite and positive")
    seed_everything(seed)
    x_train, m_train = load_annotations(annotation_dir, train_subjects)
    x_val, m_val = load_annotations(annotation_dir, [val_subject])
    model = ArtifactNet(model_file).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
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
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite artifact training loss")
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(x)
        model.eval()
        val_sum = 0.0
        with torch.inference_mode():
            for x, y in val_loader:
                loss = loss_fn(model(x.to(device)), y.to(device))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite artifact validation loss")
                val_sum += float(loss) * len(x)
        row = {"epoch": epoch, "train_loss": train_sum/len(x_train),
               "val_loss": val_sum/len(x_val)}
        history.append(row)
        write_json(output.parent / "artifact_history.json", history)
        print(f"TinyPPG epoch {epoch}/{epochs} | train loss {row['train_loss']:.4f} | "
              f"validation loss {row['val_loss']:.4f}", flush=True)
        if row["val_loss"] < best - 1e-5:
            best, wait = row["val_loss"], 0
            torch.save({"model_state": model.state_dict(), "fs": FS,
                        "train_subjects": train_subjects, "val_subject": val_subject,
                        "tinyppg_source_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                        "annotation_dir": str(annotation_dir.resolve()),
                        "mask_polarity": "1=artifact", "seed": seed, "learning_rate": lr,
                        "annotation_sha256": {s: sha256_file(annotation_dir / f"{s}.npz")
                                              for s in train_subjects + [val_subject]},
                        "best_epoch": epoch}, output)
        else:
            wait += 1
            if wait >= 6:
                break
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def clean_crop_bounds(artifact_probability: np.ndarray, threshold: float,
                      min_seconds: int, fs: int = FS, *,
                      clean_at_threshold: bool = False) -> tuple[int, int] | None:
    probability = np.asarray(artifact_probability)
    if probability.ndim != 1 or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Expected one finite artifact probability per PPG sample")
    if not 0 < threshold < 1 or min_seconds <= 0 or fs <= 0:
        raise ValueError("Invalid crop threshold, duration, or sample rate")
    clean = probability <= threshold if clean_at_threshold else probability < threshold
    edges = np.flatnonzero(np.diff(np.r_[False, clean, False]))
    if not len(edges):
        return None
    lengths = edges[1::2] - edges[::2]
    best = int(np.argmax(lengths))
    if lengths[best] < min_seconds * fs:
        return None
    return int(edges[2*best]), int(edges[2*best+1])


def longest_clean_crop(x: np.ndarray, artifact_probability: np.ndarray,
                       threshold: float, min_seconds: int, fs: int = FS) -> np.ndarray | None:
    if np.asarray(x).shape != np.asarray(artifact_probability).shape:
        raise ValueError("PPG and artifact probabilities must have identical sample alignment")
    bounds = clean_crop_bounds(artifact_probability, threshold, min_seconds, fs)
    return None if bounds is None else x[bounds[0]:bounds[1]]


def accepted_crops(x: np.ndarray, probabilities: np.ndarray, threshold: float,
                   min_seconds: int, fs: int = FS, *,
                   clean_at_threshold: bool = False) -> tuple[list[np.ndarray], np.ndarray, list]:
    if x.shape != probabilities.shape:
        raise ValueError("Detector probabilities must match every input PPG sample")
    windows, indices, bounds = [], [], []
    for i, (signal, probability) in enumerate(zip(x, probabilities)):
        selected = clean_crop_bounds(probability, threshold, min_seconds, fs,
                                     clean_at_threshold=clean_at_threshold)
        if selected is not None:
            windows.append(signal[selected[0]:selected[1]])
            indices.append(i)
            bounds.append(selected)
    return windows, np.asarray(indices, np.int64), bounds


class SegmentationOnlyDetector(nn.Module):
    """Frozen TA detector without its unused contrastive-training projection.

    Keep upstream segmentation code and learned values unchanged. Do not expose
    a misleading embedding output after replacing the training-only branch.
    Tiny-PPG Section 2.2.2 removes that projection head at inference too.
    """

    def __init__(self, detector: nn.Module):
        super().__init__()
        if detector.training or any(p.requires_grad for p in detector.parameters()):
            raise ValueError("Freeze the detector before constructing segmentation-only inference")
        if not hasattr(detector, "proj"):
            raise ValueError("Expected the reviewed TinyPPG contrastive projection branch")
        import copy
        self.detector = copy.deepcopy(detector)
        self.detector.proj = nn.Identity()
        self.eval()

    def forward(self, x):
        return {"seg": self.detector(x)["seg"]}


def load_watch_detector(package: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Load the reviewed TA inference bundle, preserving its pad/crop alignment.

    This is an external 25 Hz watch-study detector, not a substitute for the
    subject-disjoint native-64-Hz detector used by the public framework.
    """
    package = package.resolve()
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        path = (package / name).resolve()
        if package not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"TinyPPG package fingerprint mismatch: {name}")
    weight_name = "weights/tinyppg_dalia_25hz_preprocessing_zip.pt"
    metadata = json.loads((package / Path(weight_name).with_suffix(".json")).read_text(encoding="utf-8"))
    config = metadata["config"]
    if (config.get("sample_rate_hz") != 25 or config.get("window_samples") != 750
            or config.get("bandpass_hz") != [0.9, 5.0]
            or config.get("label") != "published manual mask, 1=artifact, 0=clean; nearest timestamp from 64 Hz"):
        raise ValueError("TinyPPG watch input/output contract differs from the reviewed bundle")
    if manifest[weight_name] != metadata["verification"]["checkpoint_sha256"]:
        raise ValueError("TinyPPG checkpoint metadata disagrees with the manifest")
    module_name = "_watch_tinyppg_" + manifest[weight_name][:12]
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            module_name, package / "__init__.py", submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    from importlib import import_module
    supplied = import_module(module_name + ".use_weights")
    # Compare the actual supplied preprocessing, not just a human-readable label.
    from .data import preprocess_window
    t = np.arange(750) / 25
    probe = 1000 + 200 * np.sin(2 * np.pi * 1.4 * t) + 10 * np.sin(2 * np.pi * 0.2 * t)
    if not np.array_equal(supplied.preprocess_window(probe, fs=25), preprocess_window(probe, fs=25)):
        raise ValueError("Supplied TinyPPG preprocessing differs from the HR input")
    model = supplied.load_detector(package / weight_name, str(device))
    model.requires_grad_(False)
    model.eval()
    provenance = {"checkpoint_sha256": manifest[weight_name], "package_sha256": manifest,
                  "fs": 25, "output_polarity": "1=artifact", "source": "TA-supplied external PPG-DaLiA detector",
                  "upstream_commit": config["upstream_commit"],
                  "provider_reported_test_dice": metadata["metrics"]["test"]["dice"],
                  "provider_metrics_reproduced_locally": False,
                  "training_subject_membership_provided": False,
                  "local_segmentation_validation_available": False,
                  "parameters": sum(p.numel() for p in model.parameters())}
    return model, provenance


def watch_detector_probabilities(model: nn.Module, x: np.ndarray, batch_size: int,
                                 device: torch.device) -> np.ndarray:
    """Already prepared PPG goes directly to the frozen model; never filter twice."""
    x = np.asarray(x, np.float32)
    if (x.ndim != 2 or x.shape[1] != 750 or not len(x) or batch_size <= 0
            or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1):
        raise ValueError("Watch detector requires nonempty finite [windows,750] PPG in [0,1]")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze TinyPPG and switch to evaluation mode before HR fitting")
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            signal = torch.from_numpy(x[start:start + batch_size])[:, None].to(device)
            output = model(signal)["seg"]
            if (output.shape != signal.shape or not torch.isfinite(output).all()
                    or torch.any((output < 0) | (output > 1))):
                raise ValueError("TinyPPG must return one aligned artifact probability per PPG sample")
            probabilities.append(output[:, 0].cpu().numpy())
    return np.concatenate(probabilities)


def segmentation_metrics(mask: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    if mask.shape != probability.shape or not np.isin(mask, [0, 1]).all() or not np.isfinite(probability).all():
        raise ValueError("Segmentation metrics require aligned binary reference masks")
    reference, predicted = mask.astype(bool), probability >= threshold
    tp = int(np.sum(reference & predicted))
    fp = int(np.sum(~reference & predicted))
    fn = int(np.sum(reference & ~predicted))
    denominator = 2 * tp + fp + fn
    return {"samples": int(mask.size), "artifact_samples": int(reference.sum()),
            "accuracy": float(np.mean(reference == predicted)),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / denominator if denominator else None}


def calibrate_detector(x_val: np.ndarray, masks_val: np.ndarray, probabilities: np.ndarray,
                       min_coverage: float = 0.5, fs: int = FS) -> dict:
    """Select acceptance using validation artifact labels, before HR training.

    Minimize reference artifact fraction in accepted crops subject to coverage.
    Ties prefer segmentation F1, coverage, then longer minimum crop duration.
    No held-out subject or HR test target participates in this selection.
    """
    if not len(x_val) or not 0 < min_coverage <= 1:
        raise ValueError("Calibration needs validation windows and coverage in (0, 1]")
    if not np.array_equal(np.unique(masks_val), [0, 1]):
        raise ValueError("Validation annotations need both clean and artifact samples for detector calibration")
    candidates = []
    for threshold in (0.3, 0.5, 0.7, 0.9, 0.95):
        segmentation = segmentation_metrics(masks_val, probabilities, threshold)
        for seconds in (8, 12, 16):
            crops, indices, bounds = accepted_crops(x_val, probabilities, threshold, seconds, fs)
            crop_masks = [masks_val[i, left:right] for i, (left, right) in zip(indices, bounds)]
            contamination = float(np.concatenate(crop_masks).mean()) if crop_masks else None
            candidates.append({"threshold": threshold, "min_clean_seconds": seconds,
                               "coverage": len(indices) / len(x_val), "accepted": len(indices),
                               "retained_sample_fraction": sum(map(len, crops)) / x_val.size,
                               "accepted_artifact_fraction": contamination,
                               "segmentation": segmentation})
    viable = [c for c in candidates if c["coverage"] >= min_coverage]
    if not viable:
        raise ValueError("No detector operating point meets validation coverage; framework cannot train")
    selected = min(viable, key=lambda c: (c["accepted_artifact_fraction"],
                                          -(c["segmentation"]["f1"] or 0.),
                                          -c["coverage"], -c["min_clean_seconds"], c["threshold"]))
    return {"selected": selected, "candidates": candidates, "min_validation_coverage": min_coverage,
            "rule": "lowest validation crop artifact fraction; ties: F1, coverage, duration, threshold"}


def detector_probabilities(model: ArtifactNet, x: np.ndarray, device: torch.device,
                           batch_size: int) -> np.ndarray:
    model.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            logits = model(torch.from_numpy(x[start:start+batch_size]).to(device))
            batches.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(batches)
