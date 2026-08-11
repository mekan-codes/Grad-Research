from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = ROOT / "HEART-RATE-ESTIMATION-MODEL"
PREPARED_CSV_DIR = ROOT / "preprocessing" / "preprocessed_files" / "ppg_dalia_25hz" / "csv_subjects"
TINYPPG_CHECKPOINT = ROOT / "tiny_ppg" / "checkpoints" / "best_tinyppg_artifact_detector.pth"
RUN_ROOT = ROOT / "hr_model" / "checkpoints" / "loso_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LOSO with one raw HR checkpoint tested before/after TinyPPG cleaning.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--subjects", default="auto", help="'auto' or comma list, for example S1,S2.")
    parser.add_argument("--folds", default="auto", help="'auto' or comma list, for example S1.")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--log-every-batches", type=int, default=5)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--prepared-dir", default=str(PREPARED_CSV_DIR))
    parser.add_argument("--tinyppg-checkpoint", default=str(TINYPPG_CHECKPOINT))
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else RUN_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "colab_loso_25hz_config.yaml"
    write_config(
        config_path,
        prepared_dir=Path(args.prepared_dir),
        tinyppg_checkpoint=Path(args.tinyppg_checkpoint),
        output_dir=output_dir,
        epochs=int(args.epochs),
        threshold=float(args.threshold),
        log_every_batches=int(args.log_every_batches),
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        max_test_batches=args.max_test_batches,
    )
    cmd = [
        sys.executable,
        str(HR_ROOT / "scripts" / "run_loso_experiment.py"),
        "--config",
        str(config_path),
        "--subjects",
        "auto",
        "--folds",
        "auto",
        "--output-dir",
        str(output_dir),
    ]
    if args.max_folds is not None:
        cmd.extend(["--max-folds", str(args.max_folds)])
    cmd[cmd.index("--subjects") + 1] = str(args.subjects)
    cmd[cmd.index("--folds") + 1] = str(args.folds)
    print("Running LOSO in Colab.", flush=True)
    print("Training HR once on raw PPG; TinyPPG is frozen test-time crop/abstain only.", flush=True)
    print("Prepared CSVs:", args.prepared_dir, flush=True)
    print("TinyPPG checkpoint:", args.tinyppg_checkpoint, flush=True)
    print("Subjects:", args.subjects, flush=True)
    print("Folds:", args.folds, flush=True)
    print("Output:", output_dir, flush=True)
    return int(subprocess.run(cmd, cwd=HR_ROOT).returncode)


def write_config(
    path: Path,
    prepared_dir: Path,
    tinyppg_checkpoint: Path,
    output_dir: Path,
    epochs: int,
    threshold: float,
    log_every_batches: int,
    max_train_batches: int | None,
    max_val_batches: int | None,
    max_test_batches: int | None,
) -> None:
    path.write_text(
        f"""inherits: "{(HR_ROOT / 'configs' / 'watch25_loso.yaml').as_posix()}"
use_amp: false
data:
  prepared_dir: "{prepared_dir.as_posix()}"
  data_dir: "{prepared_dir.as_posix()}"
  sampling_rate_hz: 25
  target_hz: 25
  max_train_batches: {yaml_int_or_null(max_train_batches)}
  max_val_batches: {yaml_int_or_null(max_val_batches)}
  max_test_batches: {yaml_int_or_null(max_test_batches)}
tinyppg:
  model_dir: "{(ROOT / 'Tiny-PPG-master').as_posix()}"
  checkpoint_path: "{tinyppg_checkpoint.as_posix()}"
  threshold: {threshold}
  artifact_output_mode: artifact_probability
  artifact_class_index: 1
  require_checkpoint: true
training:
  use_amp: false
  epochs: {epochs}
  max_epochs: {epochs}
  log_every_batches: {log_every_batches}
  max_train_batches: {yaml_int_or_null(max_train_batches)}
  max_val_batches: {yaml_int_or_null(max_val_batches)}
  hr_checkpoint_dir: "{(output_dir / 'checkpoints' / 'raw').as_posix()}"
evaluation:
  max_test_batches: {yaml_int_or_null(max_test_batches)}
paths:
  output_dir: "{output_dir.as_posix()}"
  checkpoint_dir: "{(output_dir / 'checkpoints').as_posix()}"
  log_dir: "{(output_dir / 'logs').as_posix()}"
""",
        encoding="utf-8",
    )


def yaml_int_or_null(value: int | None) -> str:
    return "null" if value is None else str(int(value))


if __name__ == "__main__":
    raise SystemExit(main())
