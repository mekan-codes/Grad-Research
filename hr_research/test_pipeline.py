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
        original_x, original_y = data["x"].copy(), data["y"].copy()
    # Start/stop events, or a missing events file, must not alter HR inputs/targets.
    pd.DataFrame({"timestamp_ns": [base], "event_type": ["start_recording"],
                  "event_value": ["start_recording"]}).to_csv(session / "events.csv", index=False)
    annotation_audit = audit_session(session)
    assert annotation_audit["ready"] and not annotation_audit["activity_markers_present"]
    assert annotation_audit["warnings"]
    for suffix in ("unmarked", "no_events"):
        if suffix == "no_events":
            (session / "events.csv").unlink()
        unmarked_output = tmp_path / f"P001_{suffix}.npz"
        prepare_session(session, "P001", unmarked_output)
        with np.load(unmarked_output, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["x"], original_x)
            np.testing.assert_array_equal(data["y"], original_y)
            assert set(data["activity"]) == {"UNKNOWN"}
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


def test_watch_loader_does_not_require_activity_labels(tmp_path):
    from hr_research.watch_train import load_prepared
    np.savez(tmp_path / "P001_session.npz", fs=25, subject_id="P001", session_id="session",
             x=np.ones((2, 750), np.float32), y=np.array([80., 85.], np.float32))
    records = load_prepared(tmp_path)
    assert records["P001"]["activity"] == ["UNKNOWN", "UNKNOWN"]
    np.testing.assert_array_equal(records["P001"]["y"], [80., 85.])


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


def test_quality_pooling_preserves_raw_model_and_handles_unusable_quality():
    from hr_research.model import QualityWeightedHR
    torch.set_num_threads(2)
    torch.manual_seed(17)
    raw, weighted = HeartRateCNN().eval(), QualityWeightedHR().eval()
    weighted.load_state_dict(raw.state_dict(), strict=True)
    assert sum(p.numel() for p in weighted.parameters()) == 33233
    x = torch.rand(2, 750)
    with torch.inference_mode():
        plain = raw(x)
        assert weighted(x, quality=torch.ones_like(x)) == pytest.approx(plain, abs=2e-5)
        assert weighted(x, quality=torch.zeros_like(x)) == pytest.approx(plain, abs=2e-5)
    quality = torch.zeros(1, 750)
    quality[:, 100:200] = 1
    weights = weighted.feature_weights(quality, torch.tensor([750]))
    assert weights.shape == (1, 47) and weights.max() > 0
    centers = torch.arange(47) * 16
    # Four convolution kernels give an 87-sample receptive field (radius 43).
    outside = (centers + 43 < 100) | (centers - 43 >= 200)
    assert torch.all(weights[0, outside] == 0)
    weighted.train()
    quality = torch.rand(2, 750, requires_grad=True)
    weighted.training_loss(x, torch.tensor([80., 90.]), quality=quality).backward()
    assert quality.grad is None  # HR fitting cannot update the detector through quality.
    assert weighted.convolutions[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="requires aligned"):
        weighted(x)
    with pytest.raises(ValueError, match="finite clean probabilities"):
        weighted(x, quality=torch.full_like(x, float("nan")))


def test_quality_model_padding_alignment_and_checkpoint_identity(tmp_path):
    from hr_research.model import QualityWeightedHR, QUALITY_MODEL_VERSION, MODEL_VERSION
    from hr_research.training import predict, collate_windows, load_hr_checkpoint, WindowDataset
    torch.set_num_threads(2)
    model = QualityWeightedHR().eval()
    rng = np.random.default_rng(22)
    x = [rng.random(n).astype(np.float32) for n in [513, 750]]
    q = [rng.random(n).astype(np.float32) for n in [513, 750]]
    alone = predict(model, x, 1, torch.device("cpu"), quality=q)
    together = predict(model, x, 2, torch.device("cpu"), quality=q)
    assert together == pytest.approx(alone, abs=3e-5)
    batch = collate_windows([(torch.from_numpy(a), 80., torch.from_numpy(b)) for a, b in zip(x, q)])
    batch[0][0, 513:] = 12345
    batch[3][0, 513:] = 12345
    with torch.inference_mode():
        assert model(batch[0], batch[2], quality=batch[3]).numpy() == pytest.approx(alone, abs=3e-5)
    with pytest.raises(ValueError, match="aligned|align"):
        WindowDataset(x, [80., 90.], [np.ones(500), np.ones(750)])
    with pytest.raises(ValueError, match="align"):
        predict(model, x, 2, torch.device("cpu"), quality=[np.ones(500), np.ones(750)])
    path = tmp_path / "quality.pt"
    torch.save({"model_state": model.state_dict(), "model_version": QUALITY_MODEL_VERSION,
                "fs": 25, "dataset": "ppg_dalia"}, path)
    assert isinstance(load_hr_checkpoint(path, 25, torch.device("cpu")), QualityWeightedHR)
    with pytest.raises(ValueError, match="architecture"):
        load_hr_checkpoint(path, 25, torch.device("cpu"), expected_version=MODEL_VERSION)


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


def test_detector_validation_loss_averages_every_batch(tmp_path):
    import json
    from hr_research.artifact import train_detector
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    for subject, levels in (("S1", [0.2, 0.8]), ("S2", [0.1, 0.4, 0.9])):
        x = np.stack([np.full(1920, level, np.float32) for level in levels])
        mask = np.stack([np.full(1920, float(i % 2), np.float32) for i in range(len(levels))])
        np.savez(annotations / f"{subject}.npz", subject_id=subject, fs=64,
                 x=x, artifact_mask=mask)
    source = tmp_path / "fixture_detector.py"
    source.write_text(
        "import torch\nfrom torch import nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self, filter_size, kernel_sizes):\n"
        "        super().__init__()\n        self.conv = nn.Conv1d(1, 1, 1)\n"
        "    def forward(self, x):\n"
        "        return {'seg': torch.sigmoid(self.conv(x))}\n"
    )
    checkpoint = tmp_path / "fit" / "artifact_best.pt"
    report = train_detector(annotations, ["S1"], "S2", checkpoint, 1, 2,
                            torch.device("cpu"), 42, source)
    model = load_detector(checkpoint, "S3", torch.device("cpu"), source)
    with np.load(annotations / "S2.npz") as data, torch.inference_mode():
        x = torch.from_numpy(data["x"])
        mask = torch.from_numpy(data["artifact_mask"])
        expected = torch.nn.functional.binary_cross_entropy_with_logits(model(x), mask).item()
    history = json.loads((checkpoint.parent / "artifact_history.json").read_text())
    assert expected > 0
    assert history[0]["val_loss"] == pytest.approx(expected, abs=1e-6)
    assert report["best_val_loss"] == pytest.approx(expected, abs=1e-6)


def test_framework_trains_detector_first_then_frozen_crop_hr_and_paired_evaluation(tmp_path, monkeypatch):
    """Real HR fit, synthetic detector/masks, with no scientific-performance claim."""
    import json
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
        result = real_fit(*args, **kwargs)
        assert json.loads(kwargs["history_path"].read_text()) == result[1]
        return result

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

    session_splits = []
    def checked_session_fit(*args, **kwargs):
        provenance = args[8]
        assert provenance["test_subject"] not in provenance["train_subjects"]
        assert len(provenance["train_subjects"]) == 2
        assert set(provenance["validation_sessions"]) == set(provenance["train_subjects"])
        for person in provenance["train_subjects"]:
            assert provenance["validation_sessions"][person] not in provenance["train_sessions"][person]
        assert len(args[0]) == len(args[2]) == 4
        session_splits.append(provenance)
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(watch_train, "fit_hr", checked_session_fit)
    session_output = tmp_path / "session_validation"
    prepared_records = watch_train.load_prepared(prepared)
    argv = ["watch_train", str(prepared), "--mode", "fine-tune", "--epochs", "1",
            "--patience", "1", "--output", str(session_output)]
    for person, record in prepared_records.items():
        argv += ["--validation-session", f"{person}={sorted(set(record['session']))[-1]}"]
    monkeypatch.setattr(sys, "argv", argv)
    watch_train.main()
    assert len(session_splits) == 3
    summary = json.loads((session_output / "summary.json").read_text())
    assert len(summary["subjects"]) == 3 and "spectral_comparator" in summary


def test_time_domain_ppg_baseline_and_supplied_threshold_boundary():
    from hr_research.model import pulse_peak_baseline
    from hr_research.artifact import accepted_crops
    t = np.arange(750) / 25
    for bpm in (72., 120.):
        wave = 0.5 + 0.4 * np.sin(2 * np.pi * bpm / 60 * t)
        assert pulse_peak_baseline(wave) == pytest.approx(bpm, abs=2.0)
    assert np.isnan(pulse_peak_baseline(np.ones(750)))
    # The supplied model rejects probability > .5; exactly .5 is clean.
    signal = np.ones((1, 750), np.float32)
    probability = np.full_like(signal, .5)
    assert not len(accepted_crops(signal, probability, .5, 8, 25)[1])
    assert accepted_crops(signal, probability, .5, 8, 25,
                          clean_at_threshold=True)[1].tolist() == [0]


def test_tinyppg_peaks_uses_actual_crop_without_joining_clean_islands():
    from hr_research.watch_train import tinyppg_peak_comparison
    from hr_research.model import pulse_peak_baseline
    t = np.arange(750) / 25
    signal = .5 + .4 * np.sin(2 * np.pi * np.where(t < 10, 1.2 * t, 3 * t))
    x = np.stack([signal, signal, np.ones(750)]).astype(np.float32)
    p = np.full_like(x, .9)
    p[0, :250] = .1
    p[1, :125] = .1
    p[1, -125:] = .1  # Ten clean seconds total, but no eight-second contiguous segment.
    p[2] = .1  # Accepted detector output does not guarantee measurable pulse peaks.
    y = np.array([72., 72., 80.])
    report, full, crop, indices, bounds = tinyppg_peak_comparison(x, y, p)
    assert indices.tolist() == [0, 2] and bounds == [(0, 250), (0, 750)]
    assert crop[0] == pytest.approx(pulse_peak_baseline(x[0, :250]))
    assert crop[0] == pytest.approx(72., abs=2.) and abs(full[0] - crop[0]) > 30
    assert np.isnan(crop[1:]).all()
    assert report["tinyppg_crop_peaks"]["n"] == report["paired_windows"] == 1
    assert report["accepted_windows"] == 2
    assert report["tinyppg_crop_peaks"]["coverage"] == pytest.approx(1 / 3)


def test_tinyppg_peak_mode_reuses_verified_outputs_without_hr_training(tmp_path, monkeypatch):
    import json
    import sys
    from hr_research import watch_train
    prepared, cached, output = (tmp_path / p for p in ("prepared", "cached", "output"))
    prepared.mkdir()
    (cached / "subject_P001").mkdir(parents=True)
    t = np.arange(750) / 25
    x = np.tile((.5 + .4 * np.sin(2 * np.pi * 1.2 * t)).astype(np.float32), (2, 1))
    path = prepared / "P001_session.npz"
    np.savez(path, fs=25, subject_id="P001", session_id="session", x=x, y=np.array([72., 72.]))
    probabilities = np.full_like(x, .9)
    probabilities[0, :250] = .1
    np.savez(cached / "subject_P001/detector_predictions.npz", artifact_probability=probabilities)
    config = {"prepared_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
              "detector": {"checkpoint_sha256": "fixture"}}
    (cached / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(watch_train, "load_watch_detector",
                        lambda *a: (torch.nn.Identity().eval(), config["detector"]))
    def forbidden(*args, **kwargs):
        raise AssertionError("Cached peak assessment must not train HR or rerun TinyPPG")
    monkeypatch.setattr(watch_train, "fit_hr", forbidden)
    monkeypatch.setattr(watch_train, "watch_detector_probabilities", forbidden)
    argv = ["watch_train", str(prepared), "--mode", "tinyppg-peaks", "--tinyppg-package", str(tmp_path),
            "--detector-results", str(cached), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    watch_train.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["eligible_windows"] == 2
    assert summary["accepted_windows"] == summary["estimated_windows"] == summary["paired_windows"] == 1
    predictions = pd.read_csv(output / "subject_P001/predictions.csv")
    assert predictions.loc[0, "tinyppg_crop_peak_bpm"] == pytest.approx(72., abs=2.)
    assert predictions.loc[1, "status"] == "no_clean_crop"
    bad = dict(config)
    bad["prepared_sha256"] = {path.name: "bad"}
    (cached / "config.json").write_text(json.dumps(bad))
    argv[argv.index("--output") + 1] = str(tmp_path / "invalid")
    with pytest.raises(ValueError, match="Cached detector outputs differ"):
        watch_train.main()


def test_external_watch_detector_freeze_alignment_and_integrity(tmp_path):
    import json
    from hr_research.artifact import load_watch_detector, watch_detector_probabilities
    package = tmp_path / "TinyPPG"
    (package / "weights").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    code = (
        "import torch\nfrom torch import nn\n"
        "from hr_research.data import preprocess_window\n"
        "class Detector(nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n        self.conv=nn.Conv1d(1,1,1)\n"
        "    def forward(self,x):\n        return {'seg':torch.sigmoid(self.conv(x))}\n"
        "def load_detector(path,device):\n"
        "    model=Detector()\n    model.load_state_dict(torch.load(path,weights_only=True))\n"
        "    return model.to(device).eval()\n")
    (package / "use_weights.py").write_text(code)
    fixture = torch.nn.Conv1d(1, 1, 1)
    weights = package / "weights/tinyppg_dalia_25hz_preprocessing_zip.pt"
    torch.save({"conv." + k: v for k, v in fixture.state_dict().items()}, weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    metadata = {"config": {"sample_rate_hz": 25, "window_samples": 750, "bandpass_hz": [.9, 5.],
                 "label": "published manual mask, 1=artifact, 0=clean; nearest timestamp from 64 Hz",
                 "upstream_commit": "synthetic fixture"},
                "verification": {"checkpoint_sha256": digest}, "metrics": {"test": {"dice": .5}}}
    weights.with_suffix(".json").write_text(json.dumps(metadata))
    manifest = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in package.rglob("*") if p.is_file()}
    (package / "manifest.json").write_text(json.dumps(manifest))
    model, source = load_watch_detector(package, torch.device("cpu"))
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    x = np.full((3, 750), .5, np.float32)
    assert watch_detector_probabilities(model, x, 2, torch.device("cpu")).shape == x.shape
    assert source["checkpoint_sha256"] == digest
    with pytest.raises(ValueError, match="finite"):
        watch_detector_probabilities(model, np.full((1, 750), np.nan), 1, torch.device("cpu"))
    model.train()
    with pytest.raises(ValueError, match="Freeze"):
        watch_detector_probabilities(model, x, 1, torch.device("cpu"))
    (package / "use_weights.py").write_text(code + "\n# changed\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_watch_detector(package, torch.device("cpu"))


@pytest.mark.parametrize("architecture,use_public,hr_input,temporal", [("compact", False, "crop", False), ("compact", True, "crop", False), ("both", True, "crop", False), ("compact", True, "quality", False), ("compact", True, "crop", True), ("compact", True, "inverted-crop", False)])
def test_watch_combined_benchmark_keeps_partitions_coverage_and_paired_checkpoint(tmp_path, monkeypatch, use_public, architecture, hr_input, temporal):
    import json
    import sys
    from hr_research import watch_train
    from hr_research.training import fit_hr as real_fit, load_hr_checkpoint, predict
    inverted = hr_input == "inverted-crop"
    if inverted:
        hr_input = "crop"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    t = np.arange(750) / 25
    signal = np.tile((.5 + .4 * np.sin(2 * np.pi * 1.3 * t)).astype(np.float32), (3, 1))
    signal[:, 0] = [.1, .25, .9]  # Away from the synthetic detector's polarity boundary.
    for person in ("P001", "P002", "P003"):
        for day in ("train", "validation"):
            np.savez(prepared / f"{person}_{day}.npz", fs=25, subject_id=person, session_id=day,
                     x=signal, y=np.array([72., 84., 96.], np.float32))
    public = tmp_path / "public25"
    if use_public:
        public.mkdir()
        rows = []
        for i in range(1, 16):
            path = public / f"S{i}.npz"
            np.savez(path, fs=25, subject_id=f"S{i}", x=signal,
                     y=np.array([72., 84., 96.], np.float32), start_s=np.array([0., 15., 30.]),
                     preprocessing_version=PREPROCESSING_VERSION, archive_sha256="a" * 64)
            rows.append({"subject": f"S{i}", "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        (public / "prepare_manifest.json").write_text(json.dumps({"fs": 25, "subjects": rows}))

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.marker = torch.nn.Parameter(torch.tensor(0.), requires_grad=False)

        def forward(self, x):
            probability = torch.full_like(x, .9)
            probability[..., :400] = torch.where(x[..., :1] < .8, .1, .9)
            if hr_input == "quality":
                probability = torch.where(x[..., :1] >= .8, 1., probability)
            return {"seg": probability + self.marker}

    detector = Detector().eval()
    monkeypatch.setattr(watch_train, "load_watch_detector",
                        lambda *args: (detector, {"checkpoint_sha256": "fixture"}))
    fits = []
    def checked_fit(*args, **kwargs):
        provenance = kwargs["provenance"]
        assert provenance["test_subject"] not in provenance["train_subjects"]
        if provenance.get("stage") == "public_hr_pretraining":
            assert args[4].architecture != "cornet" or provenance["path"] == "raw"
            assert provenance["validation_subject"] == "S15"
            assert "S15" not in provenance["train_subjects"]
            assert len(provenance["train_subjects"]) == 14
            assert all(s.startswith("S") for s in provenance["train_subjects"])
            if hr_input == "quality" and provenance["path"] == "combined":
                assert len(args[0]) == 42 and np.asarray(kwargs["quality_train"]).shape == (42, 750)
                assert provenance["hr_input"] == "quality"
            fits.append(provenance)
            return real_fit(*args, **kwargs)
        assert (kwargs["initial_checkpoint"] is not None) == use_public
        if provenance["input"] == "longest accepted contiguous crops":
            assert args[4].architecture == "compact"
            assert not any(p.requires_grad for p in detector.parameters())
            expected_length, expected_count = ((750, 6) if provenance.get("threshold") == .95 else (400, 4))
            assert all(len(x) == expected_length for x in args[0])
            assert len(args[0]) == len(args[2]) == expected_count
            assert provenance["detector_frozen_before_hr"]
        else:
            assert len(args[0]) == len(args[2]) == 6
            if provenance["input"] == "full windows with TinyPPG quality-weighted pooling":
                assert hr_input == "quality" and not any(p.requires_grad for p in detector.parameters())
                assert np.asarray(kwargs["quality_train"]).shape == (6, 750)
        fits.append(provenance)
        return real_fit(*args, **kwargs)
    monkeypatch.setattr(watch_train, "fit_hr", checked_fit)
    output = tmp_path / "benchmark"
    argv = ["watch_train", str(prepared), "--mode", "benchmark", "--tinyppg-package", str(tmp_path),
            "--architecture", architecture, "--hr-input", hr_input,
            "--epochs", "1", "--patience", "1", "--lr-candidates", ".0003", ".001", "--output", str(output)]
    if use_public:
        argv += ["--public-cache", str(public), "--pretrain-epochs", "1", "--pretrain-patience", "1"]
    if architecture == "both":
        argv += ["--fine-tune-strategies", "full", "head"]
    if temporal:
        argv += ["--hr-backend", "gru", "--acceptance-thresholds", ".5", ".95",
                 "--min-clean-candidates", "8", "--min-validation-coverage", ".9"]
    if inverted:
        argv += ["--watch-polarity", "inverted"]
    for person in ("P001", "P002", "P003"):
        argv += ["--validation-session", f"{person}=validation"]
    monkeypatch.setattr(sys, "argv", argv)
    watch_train.main()
    assert len(fits) == (39 if architecture == "both" else (14 if use_public else 12))
    if architecture == "both":
        comparison = json.loads((output / "comparison.json").read_text())
        assert comparison["status"] == "complete" and comparison["shared_protocol_verified"]
        compared = pd.read_csv(output / "comparison.csv")
        assert set(compared.person) == {"P001", "P002", "P003"}
        assert len(compared.query("cohort == 'all' and method == 'cornet_full'")) == 3
        assert set(compared.query("cohort == 'accepted'").n) == {4}
        assert not (output / "cornet/subject_P003/combined").exists()
        assert not (output / "cornet/pretraining/combined").exists()
        assert "cornet_crop" not in set(compared.method)
        assert comparison["published_baselines_standalone"]
        cornet = torch.load(output / "cornet/subject_P003/raw/hr_best.pt", weights_only=True)
        from hr_research.model import CORNET_VERSION
        assert cornet["model_version"] == CORNET_VERSION
        from argparse import Namespace
        baseline_config = json.loads((output / "cornet/config.json").read_text())
        baseline_args = Namespace(**{**baseline_config, "reuse_pretraining": output,
                                     "tinyppg_threshold": .95, "min_clean_seconds": 12})
        independent, _ = watch_train.reuse_public_pretraining(
            baseline_args, baseline_config["public_hr_pretraining"],
            {"checkpoint_sha256": "a_different_detector"}, torch.device("cpu"))
        assert set(independent) == {"raw"}  # Standalone baseline weights cannot depend on TinyPPG settings.
        initial_fits = len(fits)
        reused_output = tmp_path / "reused"
        reused_argv = argv.copy()
        reused_argv[reused_argv.index("--output") + 1] = str(reused_output)
        reused_argv += ["--reuse-pretraining", str(output)]
        monkeypatch.setattr(sys, "argv", reused_argv)
        watch_train.main()
        assert len(fits) - initial_fits == 36  # No public fitting is repeated; no TinyPPG/CorNET crop arm.
        for name in ("compact", "cornet"):
            report = json.loads((reused_output / name / "pretraining/summary.json").read_text())
            assert report["reused_from"] == str((output / name).resolve())
            assert not list((reused_output / name / "pretraining").rglob("*.pt"))
        partial_output = tmp_path / "partial_reuse"
        partial_argv = reused_argv.copy()
        partial_argv[partial_argv.index("--output") + 1] = str(partial_output)
        partial_argv += ["--tinyppg-threshold", ".95"]
        before_partial = len(fits)
        monkeypatch.setattr(sys, "argv", partial_argv)
        watch_train.main()
        assert len(fits) - before_partial == 37  # Only the compact public crop model is retrained.
        partial_report = json.loads((partial_output / "compact/pretraining/summary.json").read_text())
        assert partial_report["reused_paths"] == ["raw"]
        assert partial_report["trained_this_run"] == ["combined"]
        assert not (partial_output / "compact/pretraining/raw/hr_best.pt").exists()
        assert (partial_output / "compact/pretraining/combined/hr_best.pt").is_file()
        baseline_report = json.loads((partial_output / "cornet/pretraining/summary.json").read_text())
        assert baseline_report["reused_paths"] == ["raw"] and not baseline_report["trained_this_run"]
        before_invalid = len(fits)
        # A mismatched public fingerprint must fail before another model fit.
        config_path = output / "compact/config.json"
        config = json.loads(config_path.read_text())
        config["public_hr_pretraining"]["cache_sha256"]["S1"] = "bad"
        config_path.write_text(json.dumps(config))
        bad_argv = reused_argv.copy()
        bad_argv[bad_argv.index("--output") + 1] = str(tmp_path / "bad")
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(ValueError, match="Reused public pretraining"):
            watch_train.main()
        assert len(fits) == before_invalid
        output = output / "compact"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "complete" and not summary["native64_framework_complete"]
    if architecture == "compact" and use_public and hr_input == "crop" and not temporal and not inverted:
        before_diagnostic = len(fits)
        diagnostic = tmp_path / "validation_curve"
        diagnostic_argv = ["watch_train", str(prepared), "--mode", "tinyppg-validate",
                           "--tinyppg-package", str(tmp_path), "--detector-results", str(output),
                           "--output", str(diagnostic)]
        monkeypatch.setattr(sys, "argv", diagnostic_argv)
        watch_train.main()
        checked = json.loads((diagnostic / "summary.json").read_text())
        assert not checked["test_predictions_computed"] and not checked["operating_point_selected"]
        assert len(checked["candidates"]) == 15
        for fold in checked["folds"]:
            person = fold["test_person_excluded"]
            assert person not in fold["validation_sessions"]
            assert fold["validation_total"] == 6
            all_clean = next(r for r in checked["candidates"] if
                             r["test_person_excluded"] == person and r["threshold"] == .95)
            assert all_clean["n"] == 6 and all_clean["coverage"] == 1
            assert all_clean["mae"] == pytest.approx(fold["full_window_validation"]["mae"])
        assert len(fits) == before_diagnostic
        checkpoint_path = output / "subject_P001/raw/hr_best.pt"
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        checkpoint["provenance"]["train_subjects"].append("P001")
        torch.save(checkpoint, checkpoint_path)
        diagnostic_argv[-1] = str(tmp_path / "invalid_validation_curve")
        with pytest.raises(ValueError, match="different participant/session partition"):
            watch_train.main()
        assert len(fits) == before_diagnostic
    for row in summary["subjects"]:
        assert row["raw"]["n"] == 6 and row["combined"]["n"] == (6 if hr_input == "quality" or temporal else 4)
        assert row["combined"]["coverage"] == pytest.approx(1 if hr_input == "quality" or temporal else 2 / 3)
        assert row["test_acceptance"]["coverage"] == pytest.approx(1 if temporal else 2 / 3)
        assert row["raw_on_accepted"]["n"] == row["combined_full_on_accepted"]["n"] == (6 if temporal else 4)
        if temporal:
            assert row["selected_acceptance"]["threshold"] == .95
            assert row["selected_acceptance"]["source"] == "training-side validation"
            calibration = json.loads((output / f"subject_{row['test_subject']}/acceptance_candidates/calibration.json").read_text())
            assert not calibration["test_used_for_selection"]
            assert [t["feasible"] for t in calibration["trials"]] == [False, True]
    folder = output / "subject_P003"
    if inverted:
        assert summary["subjects"][0]["watch_polarity"]["transform"].startswith("1-x")
        monkeypatch.setattr(sys, "argv", ["watch_train", str(prepared), "--mode", "tinyppg-validate",
            "--tinyppg-package", str(tmp_path), "--detector-results", str(output),
            "--output", str(tmp_path / "wrong_orientation")])
        with pytest.raises(ValueError, match="original watch polarity"):
            watch_train.main()
    for kind in ("raw", "combined"):
        model_folder = folder / kind
        assert not (model_folder / ".candidate.pt").exists()
        assert not (model_folder / "selection").exists()
        assert len(list(model_folder.glob("*.pt"))) == 1
        selection = json.loads((model_folder / "selection.json").read_text())
        assert len(selection["trials"]) == (4 if architecture == "both" else 2)
        if architecture == "both":
            assert {t["fine_tune_strategy"] for t in selection["trials"]} == {"full", "head"}
        assert all(trial["history"] for trial in selection["trials"])
        assert selection["selected"]["validation_mae"] == min(
            trial["validation_mae"] for trial in selection["trials"])
    predictions = pd.read_csv(folder / "predictions.csv")
    chosen = load_hr_checkpoint(folder / "combined/hr_best.pt", 25, torch.device("cpu"))
    if temporal:
        from hr_research.model import TEMPORAL_MODEL_VERSION
        assert chosen.model_version == TEMPORAL_MODEL_VERSION
        assert summary["hr_architecture"]["model_version"] == TEMPORAL_MODEL_VERSION
    accepted = predictions.accepted.to_numpy(bool)
    expected = predict(chosen, np.tile(1 - signal if inverted else signal, (2, 1))[accepted], 32, torch.device("cpu"),
                       **({"quality": np.ones((sum(accepted), 750), np.float32)} if hr_input == "quality" else {}))
    assert predictions.loc[accepted, "combined_full_bpm"].to_numpy() == pytest.approx(expected)
    if hr_input == "quality":
        from hr_research.model import QUALITY_MODEL_VERSION
        assert summary["hr_architecture"]["model_version"] == QUALITY_MODEL_VERSION
        assert summary["numeric_availability_is_not_validated_reliability"]
        assert predictions.combined_bpm.notna().all()
        assert predictions.zero_quality_fallback.sum() == 2
        assert predictions.mean_clean_probability.between(0, 1).all()
    else:
        assert predictions.loc[~accepted, "combined_bpm"].isna().all()


def test_polarity_selection_uses_only_training_side_validation(tmp_path, monkeypatch):
    from argparse import Namespace
    from hr_research import watch_train
    from hr_research.model import MODEL_VERSION
    reference = tmp_path / "public.pt"
    torch.save({"fs": 25, "dataset": "ppg_dalia", "model_version": MODEL_VERSION,
                "model_state": HeartRateCNN().state_dict(), "provenance": {
                    "stage": "public_hr_pretraining", "path": "raw", "test_subject": None,
                    "train_subjects": [f"S{i}" for i in range(1, 15)], "validation_subject": "S15"}}, reference)
    records = {p: {"x": np.full((4, 750), .37 if p == "held_out" else .2, np.float32),
                   "y": np.full(4, 80., np.float32), "session": ["train", "train", "val", "val"]}
               for p in ("A", "B", "held_out")}
    calls = []
    def validation_predict(model, windows, batch_size, device):
        assert windows.shape == (4, 750)  # Only two named validation sessions.
        assert np.allclose(windows, .2) or np.allclose(windows, .8)
        calls.append(windows.copy())
        return np.full(len(windows), 90. if np.allclose(windows, .2) else 80.)
    monkeypatch.setattr(watch_train, "predict", validation_predict)
    args = Namespace(watch_polarity="validation", polarity_reference=reference, batch_size=32)
    adapted, report = watch_train.orient_watch_records(records, ["A", "B"],
                                    {"A": "val", "B": "val"}, args, torch.device("cpu"))
    assert len(calls) == 2 and report["inverted_validation"]["mae"] == 0
    assert not report["test_used_for_selection"] and report["reference_has_no_watch_training"]
    assert "held_out" not in report["validation_people"]
    assert np.allclose(records["held_out"]["x"], .37)
    assert np.allclose(adapted["held_out"]["x"], .63)
    for person in records:
        assert adapted[person]["y"] is records[person]["y"]
        assert adapted[person]["session"] is records[person]["session"]
    checkpoint = torch.load(reference, weights_only=True)
    checkpoint["dataset"] = "galaxy_watch_polar"
    torch.save(checkpoint, reference)
    with pytest.raises(ValueError, match="public-only raw CNN"):
        watch_train.orient_watch_records(records, ["A", "B"], {"A": "val", "B": "val"}, args, torch.device("cpu"))


def test_segmentation_only_detector_preserves_original_and_segmentation():
    from hr_research.artifact import SegmentationOnlyDetector
    class BothHeads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seg = torch.nn.Conv1d(1, 1, 3, padding=1)
            self.proj = torch.nn.Conv1d(1, 8, 1)
        def forward(self, x):
            return {"seg": self.seg(x).sigmoid(), "embed": self.proj(x)}
    original = BothHeads().eval().requires_grad_(False)
    before = {k: v.clone() for k, v in original.state_dict().items()}
    fast = SegmentationOnlyDetector(original)
    x = torch.rand(2, 1, 750)
    assert torch.equal(original(x)["seg"], fast(x)["seg"])
    assert set(fast(x)) == {"seg"} and not fast.training
    assert not any(p.requires_grad for p in fast.parameters())
    assert sum(p.numel() for p in fast.parameters()) < sum(p.numel() for p in original.parameters())
    assert all(torch.equal(v, before[k]) for k, v in original.state_dict().items())
    original.train()
    with pytest.raises(ValueError, match="Freeze"):
        SegmentationOnlyDetector(original)


def test_temporal_hr_ignores_padding_and_learns_attention(tmp_path):
    from hr_research.model import TemporalHeartRateCNN, TEMPORAL_MODEL_VERSION, MODEL_VERSION
    from hr_research.training import collate_windows, load_hr_checkpoint
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = TemporalHeartRateCNN().eval()
    short, long = torch.rand(207), torch.rand(750)
    x, _, lengths = collate_windows([(short, 80.), (long, 110.)])
    with torch.inference_mode():
        expected = model(short[None])
        assert model(x, lengths)[:1] == pytest.approx(expected, abs=2e-5)
        x[0, 207:] = float("nan")
        assert model(x, lengths)[:1] == pytest.approx(expected, abs=2e-5)
    model.train()
    loss = model.training_loss(x, torch.tensor([80., 110.]), lengths)
    loss.backward()
    assert torch.isfinite(loss)
    for module in (model.convolutions[0], model.recurrent, model.attention, model.regressor):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert sum(float(p.grad.abs().sum()) for p in module.parameters()) > 0
    path = tmp_path / "temporal.pt"
    torch.save({"model_state": model.state_dict(), "model_version": TEMPORAL_MODEL_VERSION,
                "fs": 25, "dataset": "ppg_dalia"}, path)
    assert isinstance(load_hr_checkpoint(path, 25, torch.device("cpu")), TemporalHeartRateCNN)
    with pytest.raises(ValueError, match="architecture"):
        load_hr_checkpoint(path, 25, torch.device("cpu"), expected_version=MODEL_VERSION)


def test_acceptance_calibration_refuses_infeasible_coverage(tmp_path, monkeypatch):
    from argparse import Namespace
    from hr_research import watch_train
    def forbidden_fit(*args, **kwargs):
        pytest.fail("An infeasible acceptance candidate must not train")
    monkeypatch.setattr(watch_train, "select_hr", forbidden_fit)
    x, y = np.ones((2, 750), np.float32), np.array([75., 95.])
    args = Namespace(acceptance_thresholds=[.5, .9], min_clean_candidates=[8, 12], min_validation_coverage=.5)
    with pytest.raises(ValueError, match="No acceptance candidate"):
        watch_train.select_acceptance(x, y, x, y, np.ones_like(x), np.ones_like(x),
            args, torch.device("cpu"), tmp_path / "candidates", {"test_subject": "unseen"})
    import json
    report = json.loads((tmp_path / "candidates/calibration.json").read_text())
    assert report["selected"] is None and not report["test_used_for_selection"]
    assert len(report["trials"]) == 4 and not any(t["feasible"] for t in report["trials"])


def test_cornet_padding_training_and_checkpoint_identity(tmp_path):
    from hr_research.model import CorNET, CORNET_VERSION, MODEL_VERSION
    from hr_research.training import collate_windows, load_hr_checkpoint
    torch.set_num_threads(2)
    model = CorNET().eval()
    short, long = torch.rand(200), torch.rand(750)
    padded, _, lengths = collate_windows([(short, 80.), (long, 90.)])
    with torch.inference_mode():
        expected = model(short[None])
        assert model(padded, lengths)[:1] == pytest.approx(expected, abs=1e-5)
        padded[0, 200:] = 12345  # Padding contents cannot become signal.
        assert model(padded, lengths)[:1] == pytest.approx(expected, abs=1e-5)
    model.train()
    loss = model.training_loss(padded, torch.tensor([80., 90.]), lengths)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.convolutions[0].weight.grad.abs().sum() > 0
    path = tmp_path / "cornet.pt"
    torch.save({"model_state": model.state_dict(), "model_version": CORNET_VERSION,
                "fs": 25, "dataset": "ppg_dalia"}, path)
    restored = load_hr_checkpoint(path, 25, torch.device("cpu"), public_only=True)
    assert isinstance(restored, CorNET)
    with pytest.raises(ValueError, match="architecture"):
        load_hr_checkpoint(path, 25, torch.device("cpu"), expected_version=MODEL_VERSION)
    with pytest.raises(ValueError, match="architecture"):
        load_hr_checkpoint(path, 64, torch.device("cpu"))


@pytest.mark.parametrize("architecture", ["compact", "cornet"])
def test_head_fine_tuning_keeps_encoder_weights_and_normalization_state(tmp_path, architecture):
    from argparse import Namespace
    from hr_research.model import ARCHITECTURES, make_hr_model
    from hr_research.training import fit_hr
    torch.set_num_threads(2)
    torch.manual_seed(1)
    initial = make_hr_model(ARCHITECTURES[architecture])
    before = {k: v.clone() for k, v in initial.state_dict().items()}
    source = tmp_path / "public.pt"
    torch.save({"model_state": before, "model_version": ARCHITECTURES[architecture],
                "fs": 25, "dataset": "ppg_dalia"}, source)
    args = Namespace(epochs=2, patience=2, batch_size=2, lr=.001, seed=42, fs=25,
                     dataset="galaxy_watch_polar", architecture=architecture, fine_tune_strategy="head")
    x = [np.random.default_rng(i).random(n).astype(np.float32) for i, n in enumerate([200, 750, 400, 600])]
    y = np.array([70., 75., 80., 85.], np.float32)
    checkpoint = tmp_path / "head.pt"
    model, _ = fit_hr(x, y, x, y, args, torch.device("cpu"), checkpoint, initial_checkpoint=source)
    after = model.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in before.items() if not k.startswith("regressor."))
    assert any(not torch.equal(v, after[k]) for k, v in before.items() if k.startswith("regressor."))
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["fine_tune_strategy"] == "head"
    assert saved["trainable_parameters"] == sum(p.numel() for p in initial.regressor.parameters())
    with pytest.raises(ValueError, match="public pretrained"):
        fit_hr(x, y, x, y, args, torch.device("cpu"), tmp_path / "invalid.pt")
