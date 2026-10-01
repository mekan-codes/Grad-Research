from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import pytest
import torch

from hr_research.artifact import ArtifactNet, load_annotations, load_detector, longest_clean_crop
from hr_research.data import (FS, PREPROCESSING_VERSION, WINDOW_SAMPLES,
                              aggregate_label, load_subject, preprocess_window)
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
             start_s=np.array([0.]), fs=np.int32(64), subject_id="S1",
             preprocessing_version=PREPROCESSING_VERSION, archive_sha256="a"*64)
    np.savez(masks / "S1.npz", x=x + 1, artifact_mask=np.zeros_like(x),
             subject_id="S1", fs=np.int32(64), start_s=np.array([0.]))
    from hr_research.training import sha256_file, write_json
    write_json(masks / "annotation_manifest.json", {
        "fs": 64, "mask_polarity": "1=artifact", "annotation_source": "synthetic test only",
        "labeling_method": "synthetic fixture", "alignment_reviewed": True,
        "preprocessing_version": PREPROCESSING_VERSION,
        "subject_sha256": {"S1": sha256_file(masks / "S1.npz")}})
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


def test_crop_padding_does_not_change_predictions_or_limit_bpm():
    from hr_research.training import predict
    model = HeartRateCNN().eval()
    rng = np.random.default_rng(12)
    crops = [rng.random(n).astype(np.float32) for n in (513, 750, 1920)]
    separate = predict(model, crops, 1, torch.device("cpu"))
    batched = predict(model, crops, 3, torch.device("cpu"))
    assert batched == pytest.approx(separate, abs=2e-5)
    with torch.no_grad():
        model.regressor[-1].weight.zero_()
        model.regressor[-1].bias.fill_(3.0)
    assert predict(model, crops, 3, torch.device("cpu")) == pytest.approx([220., 220., 220.])


def test_historical_caches_and_checkpoints_are_rejected(tmp_path):
    from hr_research.training import load_hr_checkpoint
    old = tmp_path / "old.pt"
    torch.save({"fs": 64, "model_state": HeartRateCNN().state_dict()}, old)
    with pytest.raises(ValueError, match="historical"):
        load_hr_checkpoint(old, 64, torch.device("cpu"))
    cache = tmp_path / "S1.npz"
    np.savez(cache, x=np.zeros((1, 1920), np.float32), y=np.array([80.]), fs=64, start_s=np.array([0.]))
    with pytest.raises(ValueError, match="Unversioned"):
        load_subject(cache)


def test_detector_calibration_and_rejection_use_validation_masks():
    from hr_research.artifact import accepted_crops, calibrate_detector
    x = np.zeros((3, 1920), np.float32)
    masks = np.ones_like(x)
    masks[0, :1280] = 0
    masks[1, :768] = 0
    # The third window has no accepted segment. Perfect probabilities are fixture data only.
    probabilities = np.where(masks == 1, 0.99, 0.01).astype(np.float32)
    calibration = calibrate_detector(x, masks, probabilities, min_coverage=0.5)
    chosen = calibration["selected"]
    assert chosen["accepted_artifact_fraction"] == 0
    assert chosen["coverage"] == pytest.approx(2/3)
    crops, indices, _ = accepted_crops(x, probabilities, chosen["threshold"], chosen["min_clean_seconds"])
    assert indices.tolist() == [0, 1]
    assert [len(crop) for crop in crops] == [1280, 768]
    with pytest.raises(ValueError, match="operating point"):
        calibrate_detector(x, masks, probabilities, min_coverage=1.0)


def test_framework_trains_detector_first_then_frozen_crop_hr_and_paired_evaluation(tmp_path, monkeypatch):
    """Real HR fit, synthetic detector/masks, with no scientific-performance claim."""
    from hr_research import run
    from hr_research.training import fit_hr as real_fit, write_json
    from argparse import Namespace
    events = []
    cache, masks, output = tmp_path / "cache", tmp_path / "masks", tmp_path / "run"
    cache.mkdir()
    masks.mkdir()
    output.mkdir()
    t = np.arange(1920) / 64
    x = np.stack([0.5 + 0.4*np.sin(2*np.pi*f*t) for f in (1.2, 1.5)]).astype(np.float32)
    x[:, 1280:] = -0.5  # Synthetic detector fixture identifies these samples as artifact.
    binary = (x < 0).astype(np.float32)
    for subject in run.SUBJECTS:
        np.savez(cache / f"{subject}.npz", x=x, y=np.array([72., 90.], np.float32),
                 start_s=np.array([0., 15.]), fs=64, subject_id=subject,
                 preprocessing_version=PREPROCESSING_VERSION, archive_sha256="a"*64)
        np.savez(masks / f"{subject}.npz", x=x, artifact_mask=binary, fs=64,
                 subject_id=subject, start_s=np.array([0., 15.]))

    class FixtureDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.marker = torch.nn.Parameter(torch.tensor(0.), requires_grad=False)

        def forward(self, value):
            return torch.where(value < 0, 4., -4.) + self.marker

    def train_detector(*args):
        events.append("detector_train")
        args[3].write_bytes(b"synthetic fixture checkpoint")

    def load_detector(*args):
        events.append("detector_freeze")
        return FixtureDetector().eval()

    def fit(*args, **kwargs):
        events.append("hr_train")
        assert all(len(crop) == 1280 for crop in args[0])
        assert kwargs["provenance"]["detector_frozen_before_hr"]
        assert "S1" not in kwargs["provenance"]["train_subjects"]
        assert kwargs["provenance"]["validation_subject"] == "S2"
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(run, "train_detector", train_detector)
    monkeypatch.setattr(run, "load_detector", load_detector)
    monkeypatch.setattr(run, "fit_hr", fit)
    args = Namespace(output=output, cache=cache, fs=64, experiment="framework",
                     artifact_annotations=masks, tinyppg_model_file=tmp_path / "model.py",
                     artifact_epochs=1, artifact_batch_size=2, min_validation_coverage=0.5,
                     max_train_windows=None, max_eval_windows=None, seed=42,
                     epochs=1, patience=1, batch_size=4, lr=1e-3, development=True)
    row = run.run_fold("S1", args, torch.device("cpu"))
    assert events == ["detector_train", "detector_freeze", "hr_train"]
    assert row["coverage"] == 1
    assert row["raw"]["n"] == row["raw_on_accepted"]["n"] == row["cleaned_on_accepted"]["n"] == 2
    assert row["status"] == "development"
    prediction_rows = pd.read_csv(output / "fold_S1" / "predictions.csv")
    assert prediction_rows["target_bpm"].tolist() == [72., 90.]
    assert prediction_rows["crop_end_s"].tolist() == [20., 20.]


def test_default_framework_cannot_silently_run_raw(tmp_path):
    from hr_research.run import loso, parser
    args = parser().parse_args(["loso", "--output", str(tmp_path / "run")])
    with pytest.raises(ValueError, match="Framework requires"):
        loso(args)
    assert not args.output.exists()


def test_reviewed_annotation_subset_keeps_exact_subject_and_window_alignment(tmp_path, monkeypatch):
    from hr_research import run
    from hr_research.training import sha256_file, write_json
    monkeypatch.setattr(run, "SUBJECTS", ("S1",))
    cache, masks = tmp_path / "cache", tmp_path / "masks"
    cache.mkdir()
    masks.mkdir()
    x = np.stack([np.zeros(1920), np.ones(1920)]).astype(np.float32)
    np.savez(cache / "S1.npz", x=x, y=np.array([80., 90.]), start_s=np.array([0., 15.]),
             fs=64, subject_id="S1", preprocessing_version=PREPROCESSING_VERSION, archive_sha256="a"*64)
    annotation = masks / "S1.npz"
    np.savez(annotation, x=x[1:], artifact_mask=np.zeros((1, 1920)), start_s=np.array([15.]),
             subject_id="S1", fs=64)
    manifest = {"fs": 64, "mask_polarity": "1=artifact", "annotation_source": "synthetic fixture only",
                "labeling_method": "fixture", "alignment_reviewed": True,
                "preprocessing_version": PREPROCESSING_VERSION,
                "subject_sha256": {"S1": sha256_file(annotation)}}
    write_json(masks / "annotation_manifest.json", manifest)
    assert run.verify_annotation_alignment(masks, cache)["alignment_reviewed"]
    np.savez(annotation, x=x[1:], artifact_mask=np.zeros((1, 1920)), start_s=np.array([16.]),
             subject_id="S1", fs=64)
    manifest["subject_sha256"]["S1"] = sha256_file(annotation)
    write_json(masks / "annotation_manifest.json", manifest)
    with pytest.raises(ValueError, match="timestamps"):
        run.verify_annotation_alignment(masks, cache)


def test_watch_external_assessment_and_finetuning_stay_separate(tmp_path, monkeypatch):
    import json
    import sys
    from hr_research import watch_train
    from hr_research.model import MODEL_VERSION
    from hr_research.training import fit_hr as real_fit
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for subject in ("P001", "P002", "P003"):
        for session in ("day1", "day2"):
            session_id = f"{subject}_{session}"
            signal = np.tile((0.5 + 0.4*np.sin(np.arange(750)/25*2*np.pi*1.3)).astype(np.float32), (2, 1))
            np.savez(prepared / f"{session_id}.npz", fs=25, subject_id=subject, session_id=session_id,
                     x=signal, y=np.array([78., 78.], np.float32), activity=np.array(["REST", "REST"]))
    checkpoint = tmp_path / "public25.pt"
    torch.save({"model_version": MODEL_VERSION, "fs": 25, "dataset": "ppg_dalia",
                "model_state": HeartRateCNN().state_dict()}, checkpoint)

    def no_local_fit(*args, **kwargs):
        pytest.fail("External assessment must never fit on watch participants")

    monkeypatch.setattr(watch_train, "fit_hr", no_local_fit)
    external = tmp_path / "external"
    monkeypatch.setattr(sys, "argv", ["watch_train", str(prepared), "--mode", "external",
                                     "--init-checkpoint", str(checkpoint), "--output", str(external)])
    watch_train.main()
    report = json.loads((external / "summary.json").read_text())
    assert report["mode"] == "external"
    assert all(r["raw"]["n"] == 4 for r in report["subjects"])
    assert report["ecg_reference_requires_trace_review"]

    splits = []
    def checked_fit(*args, **kwargs):
        provenance = args[8]
        assert provenance["test_subject"] not in provenance["train_subjects"]
        assert provenance["validation_subject"] not in provenance["train_subjects"]
        assert len(args[0]) == len(args[2]) == 4  # Both sessions of a person stay in one partition.
        splits.append(provenance)
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(watch_train, "fit_hr", checked_fit)
    fine = tmp_path / "fine"
    monkeypatch.setattr(sys, "argv", ["watch_train", str(prepared), "--mode", "fine-tune",
                                     "--epochs", "1", "--patience", "1", "--output", str(fine)])
    watch_train.main()
    assert len(splits) == 3
    assert json.loads((fine / "summary.json").read_text())["mode"] == "fine-tune"
