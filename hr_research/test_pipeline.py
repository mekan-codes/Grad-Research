from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import pytest
import torch

from hr_research.artifact import ArtifactNet, load_annotations, load_detector, longest_clean_crop
from hr_research.data import FS, WINDOW_SAMPLES, aggregate_label, preprocess_window
from hr_research.custom_data import audit_session, prepare_session
from hr_research.model import HeartRateCNN, spectral_baseline
from hr_research.run import holdout_split, verify_annotation_alignment


def test_ecg_label_intervals_not_spread_across_recording():
    # ECG labels for [0,8), [2,10), ... have centers 4,6,... .
    labels = np.arange(20, dtype=float) + 60
    assert aggregate_label(labels, 0, 14) == pytest.approx(62.0)
    assert aggregate_label(labels, 4, 18) == pytest.approx(63.0)
    assert aggregate_label(labels, 50, 60) is None


def test_preprocessing_contract_and_spectral_sanity():
    bpm = 84.0
    t = np.arange(WINDOW_SAMPLES) / FS
    raw = np.sin(2 * np.pi * bpm / 60 * t) + 0.2 * np.sin(4 * np.pi * bpm / 60 * t)
    prepared = preprocess_window(raw)
    assert prepared is not None and prepared.shape == (1920,)
    assert prepared.min() == pytest.approx(0.0)
    assert prepared.max() == pytest.approx(1.0)
    assert spectral_baseline(prepared) == pytest.approx(bpm, abs=2)


def test_fold_is_subject_disjoint_and_model_accepts_crop():
    train, val = holdout_split("S15")
    assert val == "S1"
    assert len(train) == 13 and "S15" not in train and "S1" not in train
    model = HeartRateCNN().eval()
    with torch.inference_mode():
        assert torch.isfinite(model(torch.ones(2, 1920))).all()
        assert torch.isfinite(model(torch.ones(1, 640))).all()
    loss = model.training_loss(torch.rand(2, 750), torch.tensor([72., 105.]))
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())


def test_clean_crop_and_checkpoint_provenance(tmp_path):
    x = np.arange(1920, dtype=np.float32)
    probability = np.ones(1920, dtype=np.float32)
    probability[400:1200] = 0
    assert len(longest_clean_crop(x, probability, 0.5, 8)) == 800
    assert longest_clean_crop(x, probability, 0.5, 13) is None
    np.savez(tmp_path / "S1.npz", subject_id="S2", fs=64,
             x=np.zeros((1, 1920), np.float32),
             artifact_mask=np.zeros((1, 1920), np.float32))
    with pytest.raises(ValueError, match="subject_id"):
        load_annotations(tmp_path, ["S1"])
    model_file = tmp_path / "model.py"
    model_file.write_text(
        "import torch\nfrom torch import nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self, filter_size, kernel_sizes):\n"
        "        super().__init__()\n        self.conv = nn.Conv1d(1, 1, 1)\n"
        "    def forward(self, x):\n"
        "        return {'seg': torch.sigmoid(self.conv(x))}\n"
    )
    path = tmp_path / "detector.pt"
    detector = ArtifactNet(model_file).eval()
    with torch.inference_mode():
        assert detector(torch.zeros(1, 1920)).shape == (1, 1920)
    torch.save({"fs": 64, "train_subjects": ["S1"], "val_subject": "S2",
                "tinyppg_source_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                "model_state": detector.state_dict()}, path)
    with pytest.raises(ValueError, match="leaked"):
        load_detector(path, "S1", torch.device("cpu"), model_file)
    assert isinstance(load_detector(path, "S3", torch.device("cpu"), model_file), ArtifactNet)


def test_artifact_windows_must_match_hr_inputs(tmp_path, monkeypatch):
    from hr_research import run
    monkeypatch.setattr(run, "SUBJECTS", ("S1",))
    cache = tmp_path / "cache"
    masks = tmp_path / "masks"
    cache.mkdir()
    masks.mkdir()
    x = np.zeros((1, 1920), np.float32)
    np.savez(cache / "S1.npz", x=x, y=np.array([80.], np.float32),
             start_s=np.array([0.]), fs=np.int32(64))
    np.savez(masks / "S1.npz", x=x + 1, artifact_mask=np.zeros_like(x),
             subject_id="S1", fs=np.int32(64))
    with pytest.raises(ValueError, match="windows differ"):
        verify_annotation_alignment(masks, cache)


def test_watch_session_path_and_missing_signal_gate(tmp_path):
    session = tmp_path / "session_test"
    session.mkdir()
    base = 1_700_000_000_000_000_000
    seconds = 90
    watch_t = np.arange(seconds*25) / 25
    ecg_t = np.arange(seconds*130) / 130
    watch_ns = base + np.rint(watch_t*1e9).astype(np.int64)
    ecg_ns = base + np.rint(ecg_t*1e9).astype(np.int64)
    ppg = np.sin(2*np.pi*80/60*watch_t)
    beats = np.arange(0.75, seconds-0.5, 0.75)
    ecg = sum(1200*np.exp(-0.5*((ecg_t-beat)/0.012)**2) for beat in beats)
    (session / "metadata.json").write_text('{"ppg_channel":"green","ecg_unit":"microvolts"}')
    pd.DataFrame({"timestamp_ns": watch_ns, "elapsed_ms": watch_t*1000,
                  "ppg_green": ppg}).to_csv(session / "watch_ppg.csv", index=False)
    pd.DataFrame({"timestamp_ns": watch_ns, "elapsed_ms": watch_t*1000,
                  "accel_x": 0, "accel_y": 0, "accel_z": 0}).to_csv(session / "watch_imu.csv", index=False)
    pd.DataFrame({"timestamp_ns": ecg_ns, "elapsed_ms": ecg_t*1000,
                  "ecg_uv": ecg}).to_csv(session / "polar_ecg.csv", index=False)
    pd.DataFrame({"timestamp_ns": [base+1_000_000_000], "elapsed_ms": [1000],
                  "event": ["activity_marker"], "label": ["REST_1"]}).to_csv(
                      session / "events.csv", index=False)
    assert audit_session(session)["ready"]
    output = tmp_path / "P001_session_test.npz"
    report = prepare_session(session, "P001", output)
    assert report["windows"] >= 3
    with np.load(output, allow_pickle=False) as data:
        assert data["x"].shape[1] == 750
        assert float(np.median(data["y"])) == pytest.approx(80, abs=2)
    ppg[:5*25] = 0
    watch_ns[5*25:] += 2_500_000_000
    pd.DataFrame({"timestamp_ns": watch_ns, "elapsed_ms": watch_t*1000,
                  "ppg_green": ppg}).to_csv(session / "watch_ppg.csv", index=False)
    assert audit_session(session)["ready"]
    warmup_output = tmp_path / "P001_warmup.npz"
    prepare_session(session, "P001", warmup_output)
    with np.load(warmup_output, allow_pickle=False) as data:
        assert data["start_ns"].min() >= base + 15_000_000_000
    pd.DataFrame({"timestamp_ns": [], "elapsed_ms": [], "ppg_green": []}).to_csv(
        session / "watch_ppg.csv", index=False)
    assert not audit_session(session)["ready"]
