"""Export the tested P003 fold for Android, then check it against PyTorch.

Run from the repository root with PyTorch, SciPy, ONNX and ONNX Runtime installed:
    python The-app/tools/export_live_models.py
"""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hr_research.artifact import SegmentationOnlyDetector, clean_crop_bounds, load_watch_detector
from hr_research.training import load_hr_checkpoint, sha256_file
from hr_research.watch_train import load_prepared


class ArtifactScores(torch.nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = SegmentationOnlyDetector(detector)

    def forward(self, ppg):
        return self.detector(ppg[:, None])["seg"][:, 0]


def export(model, inputs, names, path):
    torch.onnx.export(model, inputs, str(path), input_names=names, output_names=["result"],
                      opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main():
    torch.set_num_threads(2)
    device = torch.device("cpu")
    run = ROOT / "runs/paper_polarity_20261103_030238/compact/subject_P003"
    raw_path, crop_path = (run / mode / "hr_best.pt" for mode in ("raw", "combined"))
    raw, crop = (load_hr_checkpoint(path, 25, device) for path in (raw_path, crop_path))
    tiny, provenance = load_watch_detector(ROOT / "data/external/tinyppg25/TinyPPG", device)
    detector = ArtifactScores(tiny).eval()
    ppg = torch.zeros((1, 750), dtype=torch.float32)
    lengths = torch.tensor([300], dtype=torch.long)
    windows = 1 - load_prepared(ROOT / "data/prepared/watch25")["P003"]["x"]
    target = ROOT / "The-app/app/src/main/assets/live_hr"
    with TemporaryDirectory() as temporary, torch.inference_mode():
        stage = Path(temporary)
        raw_rt = export(raw, (ppg,), ["ppg"], stage / "full.onnx")
        tiny_rt = export(detector, (ppg,), ["ppg"], stage / "tiny.onnx")
        crop_rt = export(crop, (ppg, lengths), ["ppg", "lengths"], stage / "crop.onnx")
        errors = dict(full_bpm=0., artifact_score=0., crop_bpm=0.)
        accepted = 0
        for window in windows:
            source = torch.from_numpy(window[None])
            inputs = {"ppg": source.numpy()}
            score = detector(source).numpy()[0]
            score_onnx = tiny_rt.run(None, inputs)[0][0]
            errors["artifact_score"] = max(errors["artifact_score"], float(np.max(abs(score - score_onnx))))
            errors["full_bpm"] = max(errors["full_bpm"], abs(raw(source).item() - raw_rt.run(None, inputs)[0].item()))
            bounds = clean_crop_bounds(score, .99, 12, 25, clean_at_threshold=True)
            assert bounds == clean_crop_bounds(score_onnx, .99, 12, 25, clean_at_threshold=True)
            if bounds is None:
                continue
            accepted += 1
            start, stop = bounds
            portion = source[:, start:stop]
            padded = np.zeros_like(inputs["ppg"])
            padded[:, :stop - start] = portion.numpy()
            exported = crop_rt.run(None, {"ppg": padded, "lengths": np.array([stop - start], np.int64)})[0]
            errors["crop_bpm"] = max(errors["crop_bpm"], abs(crop(portion).item() - exported.item()))
        assert accepted > 0
        assert errors["full_bpm"] < .001 and errors["crop_bpm"] < .001 and errors["artifact_score"] < .0001, errors
        metadata = {
            "fold": "P003",
            "sample_rate_hz": 25,
            "window_samples": 750,
            "inverted": True,
            "artifact_threshold": .99,
            "minimum_crop_samples": 300,
            "checkpoint_sha256": {"full": sha256_file(raw_path), "crop": sha256_file(crop_path),
                                  "tiny": provenance["checkpoint_sha256"]},
            "parity": {"windows": len(windows), "accepted_crops": accepted, "max_errors": errors},
        }
        target.mkdir(parents=True, exist_ok=True)
        for model_file in stage.glob("*.onnx"):
            (target / model_file.name).write_bytes(model_file.read_bytes())
        (target / "models.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metadata["parity"], indent=2))


if __name__ == "__main__":
    main()
