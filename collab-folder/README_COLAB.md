# Colab Export

Upload this whole `collab-folder` to Google Drive, then open `colab_train.ipynb` in Google Colab.

## What Is Included

```text
HEART-RATE-ESTIMATION-MODEL/
  src/
  scripts/
  configs/
  requirements.txt

Tiny-PPG-master/
  model.py
  data/

preprocessing/preprocessed_files/ppg_dalia_25hz/csv_subjects/
  S1.csv ... S15.csv

tiny_ppg/checkpoints/
  best_tinyppg_artifact_detector.pth
  artifact_eval_metrics.json

colab_scripts/
  train_tinyppg_colab.py
  evaluate_tinyppg_colab.py
  run_loso_colab.py
```

## Do I Copy Models?

For PyTorch/Colab, copy checkpoints, not live model objects.

TinyPPG is correct as:

```text
tiny_ppg/checkpoints/best_tinyppg_artifact_detector.pth
```

That checkpoint contains:

```text
model_state_dict
model_kwargs
architecture_metadata
```

So Colab can rebuild the TinyPPG model from `Tiny-PPG-master/model.py` and load the weights.

## Run In Colab

After mounting Google Drive and changing into this folder:

```bash
pip install -q -r HEART-RATE-ESTIMATION-MODEL/requirements.txt
python colab_scripts/evaluate_tinyppg_colab.py
python colab_scripts/run_loso_colab.py --subjects S1,S2 --folds S1 --epochs 1 --max-train-batches 1 --max-val-batches 1 --max-test-batches 1
```

The LOSO script trains HR once on raw PPG for each fold. The cleaned result uses the same HR checkpoint after frozen TinyPPG crop/abstain, so the comparison measures the cleaning step instead of a second HR model.

If that works, run the full LOSO training:

```bash
python colab_scripts/run_loso_colab.py --epochs 20
```

To retrain TinyPPG in Colab:

```bash
python colab_scripts/train_tinyppg_colab.py --epochs 20 --resume
python colab_scripts/evaluate_tinyppg_colab.py
```

## Outputs

LOSO outputs go to:

```text
hr_model/checkpoints/loso_runs/<timestamp>/
```

Each run writes:

```text
summary.md
fold_summary.csv
aggregate_summary.json
fold_S*/metrics/comparison.json
fold_S*/predictions.csv
```
