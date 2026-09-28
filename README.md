# PPG heart rate research

This repository contains a project-owned PPG heart rate estimator and the phone/watch collector for future recordings. The published TinyPPG artifact segmenter is an optional, separately attributed stage. The research and validation decisions are recorded in [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md).

Legacy model experiments, the superseded watch app, generated files, and bundled third-party TinyPPG code were removed from Git. The active collector remains in [The-app](The-app), including the current [data collection protocol](The-app/DATA_COLLECTION_PROTOCOL.md). Its local Android Studio settings and build outputs are ignored. Raw data, participant recordings, and checkpoints belong in ignored `data/` and `runs/`, not in Git.

`data/` is the current **computer-side, Git-ignored** storage area. The former `Data Sets/` was a tracked legacy folder and is no longer used. On the phone, completed recordings are exported as CSV files and metadata into one folder per session under **Internal storage/Download/ResearchLogger/**; this is separate from the computer's `data/` directory. Copy those session folders into `data/recordings/` for analysis. Earlier ZIP exports may remain in the phone folder and can be kept as backups.

Suggested local data layout:

```text
data/
  raw/ppg-dalia/archive.zip
  recordings/<coded-participant>/<session>/
  cache64/
  cache25/
  watch/
runs/
```

## Install

Use Python 3.11 or newer with NumPy, SciPy, pandas, PyTorch, and pytest. For example, from this directory:

```powershell
python -m pip install -e '.[test]'
python -m pytest -q hr_research/test_pipeline.py
```

Install a PyTorch build appropriate for the machine before training if the normal package resolver does not select the desired accelerator.

## Public PPG-DaLiA experiment

Supply the raw archive as an external path. The commands below use Windows PowerShell syntax:

```powershell
python -m hr_research.run prepare --archive 'C:\path\to\archive.zip' --fs 64
python -m hr_research.run loso --fs 64 --epochs 40
```

`prepare` caches one file per subject in ignored `data/cache64`. `loso` writes fold checkpoints, predictions, and metrics to ignored `runs`. The default trains the project HR model on full PPG windows and compares it with a separate spectral baseline. All 15 subjects are required in the cache even for a development one-fold run.

To check one fold without making a final performance claim:

```powershell
python -m hr_research.run loso --folds S1 --epochs 2 --max-train-windows 256 --max-eval-windows 64
```

The public 25 Hz preparation path is a separately named resampling experiment for watch transfer, not a replacement for the native 64 Hz primary result:

```powershell
python -m hr_research.run prepare --archive 'C:\path\to\archive.zip' --fs 25
python -m hr_research.run loso --fs 25 --epochs 40
```

## TinyPPG

TinyPPG's model source and weights remain external. For a strict public leave-one-subject-out artifact experiment, `loso` requires one 64 Hz binary artifact-mask NPZ for **each** S1–S15 with `subject_id`, `fs`, `x`, and `artifact_mask`, plus the cited author's `model.py`. The annotations must carry verifiable subject provenance. The bundled upstream arrays and currently available checkpoints do not meet this requirement. The command will refuse to run without all masks:

```powershell
python -m hr_research.run loso --artifact-annotations 'C:\path\to\subject_masks' --tinyppg-model-file 'C:\path\to\Tiny-PPG\model.py'
```

Before using this path, verify mask polarity against labeled traces (`1` must mean artifact), the detector's output polarity, the author source version, and the input normalization. See the protocol for why pretrained author weights are exploratory on PPG-DaLiA.

## Own watch/Polar sessions

Audit each recording before creating 25 Hz prepared windows:

```powershell
python -m hr_research.custom_data audit 'C:\path\to\session'
python -m hr_research.custom_data prepare 'C:\path\to\session' --subject-id P001 --output 'data\watch\P001_session.npz'
python -m hr_research.watch_train 'data\watch' --epochs 40
```

For public-to-watch transfer, initialize only from a **25 Hz** public HR checkpoint with `--init-checkpoint`. An optional external 25 Hz TinyPPG checkpoint can be supplied to `watch_train` along with its source file, but its training-subject provenance must be established before making participant-independent claims. Candidate ECG R peaks need trace review before final results. The currently inspected pilot sessions lack watch PPG/IMU and fail the readiness gate. Use the collector's **Pilot check** before adding new sessions; retain its JSON audit output with each recording.

## References

- Reiss et al., [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg).
- Zheng et al., [Tiny-PPG](https://arxiv.org/abs/2305.03308) and [author code](https://github.com/SZTU-wearable/Tiny-PPG).
