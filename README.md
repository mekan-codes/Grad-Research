# PPG heart-rate research

One compact project HR regressor, one public-data experiment runner, and the phone/watch collector. The implementation follows **midterm_grad_research_report_mekan (1).docx**, especially Methods III.7–8. [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md) defines the research decisions and evidence limits.

The HR network uses standard CNN layers implemented here and starts with newly initialized weights. TinyPPG is a separately cited artifact detector; its author source stays in ignored `data/external/tinyppg/model.py`. Neither a standard CNN nor fresh source code alone establishes architectural novelty.

## Active files

| File | Responsibility |
|---|---|
| `hr_research/model.py` | Four convolution layers, average pooling, scalar BPM regression |
| `hr_research/data.py` | PPG-DaLiA labels, filtering, normalization, versioned caches |
| `hr_research/training.py` | Crop batching, fitting, checkpoint contracts, metrics |
| `hr_research/artifact.py` | Cited TinyPPG adapter, fold training, validation calibration, crop selection |
| `hr_research/run.py` | Public-data preparation and LOSO evaluation |
| `hr_research/custom_data.py` | Watch/Polar session audit and ECG-derived preparation |
| `hr_research/watch_train.py` | Separate raw-CNN watch assessment and participant-disjoint fine-tuning |
| `hr_research/test_pipeline.py` | Focused data, leakage, crop and training-flow checks |
| `The-app/` | Active Android/Wear collector; see its data collection protocol |

Raw data and generated results are ignored by Git:

```text
data/
  raw/ppg-dalia/archive.zip
  recordings/<coded-person>/<session>/
  cache64/                 # primary public experiment
  cache25/                 # separate public-to-watch transfer configuration
  external/tinyppg/model.py
  research_docs/midterm_grad_research_report_mekan (1).docx
runs/<experiment>/
```

Historical prototypes, previous caches, old smoke checkpoints/results, and unverified TinyPPG weights were moved to `C:\Users\user\Desktop\Grad Research Archive\20261002-reset`. The recovery tag is `pre-hr-estimator-reset-20261002`; the new code is on `codex/hr-estimator-reset`. No raw recordings or collector data were removed. Old HR checkpoints cannot initialize the new architecture.

## Setup and primary experiment

Use Python 3.11+, NumPy, SciPy, pandas, PyTorch and pytest. On this machine, `py -3` selects the installed environment.

```powershell
py -3 -m pip install -e '.[test]'
py -3 -m pytest -q hr_research/test_pipeline.py
py -3 -m hr_research.run prepare --archive 'data\raw\ppg-dalia\archive.zip' --fs 64
```

The paper's full framework requires **sample-level artifact annotations with verified subject provenance**. This is a real data requirement; the runner refuses to replace them with pretrained weights or arbitrary synthetic labels.

```powershell
py -3 -m hr_research.run loso --experiment framework --artifact-annotations 'data\artifact_masks64' --tinyppg-model-file 'data\external\tinyppg\model.py'
```

In each fold: train TinyPPG → calibrate acceptance on validation artifact labels → freeze it → train HR on accepted crops → compare the same HR weights with and without artifact removal. Save error, coverage, segmentation quality, crop durations and per-window predictions.

An explicit raw-CNN control can be developed before annotations are ready:

```powershell
py -3 -m hr_research.run loso --experiment raw --development --folds S1 --epochs 2 --max-train-windows 256 --max-eval-windows 64
```

This command checks software and finite training. It is not a thesis accuracy result or the paper's artifact-aware experiment. Freeze settings using training-side validation before a final 15-fold run. Every run writes its split, seed, settings, model/code/data fingerprints, training history, checkpoint and metrics. Existing output folders are never overwritten.

## Watch/Polar data

Completed phone sessions are exported under `Internal storage/Download/ResearchLogger/`. Copy them into `data/recordings/`. Audit signal presence, synchronization and continuity before preparation; candidate ECG peaks still need trace review.

```powershell
py -3 -m hr_research.custom_data audit 'data\recordings\P001\session_example'
py -3 -m hr_research.custom_data prepare 'data\recordings\P001\session_example' --subject-id P001 --output 'data\watch\P001_session_example.npz'
py -3 -m hr_research.run prepare --archive 'data\raw\ppg-dalia\archive.zip' --fs 25
```

Train the separate 25 Hz public raw control before creating an external watch assessment. A 64 Hz checkpoint is refused.

```powershell
py -3 -m hr_research.run loso --experiment raw --fs 25 --output 'runs\public25'
py -3 -m hr_research.watch_train 'data\watch' --mode external --init-checkpoint 'runs\public25\fold_S1\hr_best.pt'
```

`--mode fine-tune` is a distinct local study and needs at least three different people. Sessions from the same person remain together. The watch runner currently evaluates the raw CNN; an artifact-aware watch result additionally needs a validated 25 Hz detector and its own annotations. Historical detector weights are archived. Local ECG reference review and a completed three-device pilot remain prerequisites for scientific claims.

## References

- Reiss et al., [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg).
- Zheng et al., [Tiny-PPG paper](https://arxiv.org/abs/2305.03308) and [author code](https://github.com/SZTU-wearable/Tiny-PPG).
