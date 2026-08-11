# HEART-RATE-ESTIMATION-MODEL

Internal implementation for the Grad Research 25 Hz TinyPPG + HR pipeline.

Use the VS Code launchers at the Grad Research root for normal work:

```text
preprocessing/preprocess_dataset.py
tiny_ppg/train_tinyppg.py
tiny_ppg/evaluate_tinyppg.py
hr_model/run_loso_experiment.py
```

The core internal scripts kept here are:

```text
scripts/prepare_collector_session.py
scripts/prepare_ppg_dalia.py
scripts/train_tinyppg_artifact_detector.py
scripts/evaluate_tinyppg_artifact_detector.py
scripts/run_loso_experiment.py
```

The training/evaluation code lives in `src/`.
