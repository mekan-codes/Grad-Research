# Grad Research

Working 25 Hz research pipeline for Galaxy Watch PPG heart-rate estimation.

## Objective

Compare two held-out-subject HR pipelines:

1. Raw PPG -> HR model -> BPM
2. The same raw HR model tested after frozen TinyPPG artifact detection -> longest-clean crop/abstain -> BPM

Polar H10 is the reference label for collected watch sessions. It is not an input feature to the HR model.

## Main Files

```text
preprocessing/preprocess_dataset.py
tiny_ppg/train_tinyppg.py
tiny_ppg/evaluate_tinyppg.py
hr_model/run_loso_experiment.py
```

Everything normal should run through those four files.

## Run Order

Open each file in VS Code and press Run.

1. `preprocessing/preprocess_dataset.py`
   - Edit `INPUT_PATH` at the top.
   - Accepts collected watch sessions, raw PPG-DaLiA `.pkl`, or prepared `S*.csv`.
   - Writes 25 Hz subject CSVs under `preprocessing/preprocessed_files/.../csv_subjects/`.

2. `tiny_ppg/train_tinyppg.py`
   - Trains TinyPPG artifact detection at 25 Hz from `Tiny-PPG-master/data`.
   - Writes `tiny_ppg/checkpoints/best_tinyppg_artifact_detector.pth`.

3. `tiny_ppg/evaluate_tinyppg.py`
   - Evaluates the TinyPPG detector against artifact labels.
   - Use this before trusting TinyPPG cleaning.

4. `hr_model/run_loso_experiment.py`
   - Trains/evaluates leave-one-subject-out folds.
   - Trains one raw HR checkpoint per fold.
   - Tests that same HR checkpoint on raw windows and on TinyPPG-cleaned accepted windows.
   - TinyPPG stays frozen and is used only as a test-time cleaning/abstain step.

## Sampling Contract

- Final target: 25 Hz.
- Window: 30 seconds.
- Samples per window: 750.
- PPG-DaLiA BVP is downsampled from 64 Hz to 25 Hz.
- Watch sessions are regularized onto a 25 Hz grid.
- TinyPPG label windows are resampled from 1920 samples to 750 samples.

## Current Model Path

TinyPPG detects noisy/artifact samples only. It does not cut by itself.

Cutting happens inside the HR pipeline:

```text
PPG -> TinyPPG mask -> longest-clean crop/abstain -> HR model
```

The cropper rejects cleaned windows if the longest clean segment is too short or too little clean signal remains.
