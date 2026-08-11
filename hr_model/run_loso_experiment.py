from __future__ import annotations

from datetime import datetime
import subprocess
from pathlib import Path


GRAD_ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = GRAD_ROOT / "HEART-RATE-ESTIMATION-MODEL"
PYTHON = HR_ROOT / ".venv" / "Scripts" / "python.exe"

# Edit these values, then press Run. No path typing is needed.
ASK_IN_TERMINAL = False
PREPARED_CSV_DIR = GRAD_ROOT / "preprocessing" / "preprocessed_files" / "ppg_dalia_25hz" / "csv_subjects"
TINYPPG_CHECKPOINT = GRAD_ROOT / "tiny_ppg" / "checkpoints" / "best_tinyppg_artifact_detector.pth"
MAX_FOLDS: int | None = 1
EPOCHS = 20
LOG_EVERY_BATCHES = 5
MAX_TRAIN_BATCHES: int | None =None
MAX_VAL_BATCHES: int | None =None
MAX_TEST_BATCHES: int | None=None
RUN_ROOT = GRAD_ROOT / "hr_model" / "checkpoints" / "loso_runs"
CONFIG_PATH = GRAD_ROOT / "hr_model" / "checkpoints" / "loso_25hz_config.yaml"


def main() -> int:
    prepared_dir = ask_path("25 Hz prepared subject CSV folder", PREPARED_CSV_DIR)
    tinyppg_checkpoint = ask_path("Frozen TinyPPG checkpoint", TINYPPG_CHECKPOINT)
    max_folds = ask_optional_int("Max folds blank = all subjects", MAX_FOLDS)
    output_dir = RUN_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_config(CONFIG_PATH, prepared_dir, tinyppg_checkpoint, output_dir)

    cmd = [
        str(PYTHON),
        str(HR_ROOT / "scripts" / "run_loso_experiment.py"),
        "--config",
        str(CONFIG_PATH),
        "--subjects",
        "auto",
        "--folds",
        "auto",
        "--output-dir",
        str(output_dir),
    ]
    if max_folds is not None:
        cmd.extend(["--max-folds", str(max_folds)])
    print("\nRunning LOSO: train one raw HR model, then test it raw vs TinyPPG-cleaned.")
    print("TinyPPG is frozen and used only at test time for crop/abstain.")
    result = subprocess.run(cmd, cwd=HR_ROOT)
    if result.returncode == 0:
        print(f"\nLOSO summary:\n{output_dir / 'summary.md'}")
    return int(result.returncode)


def write_config(path: Path, prepared_dir: Path, tinyppg_checkpoint: Path, output_dir: Path) -> None:
    path.write_text(
        f"""inherits: "{(HR_ROOT / 'configs' / 'watch25_loso.yaml').as_posix()}"
data:
  prepared_dir: "{prepared_dir.as_posix()}"
  data_dir: "{prepared_dir.as_posix()}"
  sampling_rate_hz: 25
  target_hz: 25
  max_train_batches: {yaml_value(MAX_TRAIN_BATCHES)}
  max_val_batches: {yaml_value(MAX_VAL_BATCHES)}
  max_test_batches: {yaml_value(MAX_TEST_BATCHES)}
tinyppg:
  model_dir: "{(GRAD_ROOT / 'Tiny-PPG-master').as_posix()}"
  checkpoint_path: "{tinyppg_checkpoint.as_posix()}"
  threshold: 0.5
  artifact_output_mode: artifact_probability
  artifact_class_index: 1
  require_checkpoint: true
training:
  epochs: {int(EPOCHS)}
  max_epochs: {int(EPOCHS)}
  log_every_batches: {int(LOG_EVERY_BATCHES)}
  max_train_batches: {yaml_value(MAX_TRAIN_BATCHES)}
  max_val_batches: {yaml_value(MAX_VAL_BATCHES)}
  hr_checkpoint_dir: "{(output_dir / 'checkpoints' / 'raw').as_posix()}"
evaluation:
  max_test_batches: {yaml_value(MAX_TEST_BATCHES)}
paths:
  output_dir: "{output_dir.as_posix()}"
  checkpoint_dir: "{(output_dir / 'checkpoints').as_posix()}"
  log_dir: "{(output_dir / 'logs').as_posix()}"
""",
        encoding="utf-8",
    )


def yaml_value(value: int | None) -> str:
    return "null" if value is None else str(int(value))


def ask_path(prompt: str, default: Path) -> Path:
    if not ASK_IN_TERMINAL:
        return default
    value = input(f"{prompt}\nDefault: {default}\nPath: ").strip().strip('"')
    return Path(value) if value else default


def ask_optional_int(prompt: str, default: int | None) -> int | None:
    if not ASK_IN_TERMINAL:
        return default
    value = input(f"{prompt}: ").strip()
    if not value:
        return default
    return int(value)


if __name__ == "__main__":
    raise SystemExit(main())
