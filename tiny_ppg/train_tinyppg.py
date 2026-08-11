from __future__ import annotations

import subprocess
from pathlib import Path


GRAD_ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = GRAD_ROOT / "HEART-RATE-ESTIMATION-MODEL"
PYTHON = HR_ROOT / ".venv" / "Scripts" / "python.exe"

# Edit these values, then press Run. No path typing is needed.
ASK_IN_TERMINAL = False
TINYPPG_DIR = GRAD_ROOT / "Tiny-PPG-master"
CHECKPOINT_OUTPUT_DIR = GRAD_ROOT / "tiny_ppg" / "checkpoints"
EPOCHS = 5
SMOKE_ONLY = False
LOG_EVERY_BATCHES = 5
RESUME_FROM_LAST = True


def main() -> int:
    tinyppg_dir = ask_path("Tiny-PPG-master folder with data/X_* and y_seg_* arrays", TINYPPG_DIR)
    output_dir = ask_path("TinyPPG checkpoint output folder", CHECKPOINT_OUTPUT_DIR)
    epochs = ask_int("Epochs", EPOCHS)
    smoke = ask_yes_no("Smoke run only? This trains 1 batch just to verify code", default=SMOKE_ONLY)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(PYTHON),
        str(HR_ROOT / "scripts" / "train_tinyppg_artifact_detector.py"),
        "--tinyppg-dir",
        str(tinyppg_dir),
        "--output-dir",
        str(output_dir),
        "--epochs",
        "1" if smoke else str(epochs),
        "--target-hz",
        "25",
        "--window-sec",
        "30",
        "--target-length",
        "750",
        "--kernel-sizes",
        "31,15,7",
        "--log-every-batches",
        str(LOG_EVERY_BATCHES),
        "--device",
        "auto",
    ]
    if smoke:
        cmd.extend(["--batch-size", "4", "--max-train-batches", "1", "--max-val-batches", "1", "--max-train-samples", "8", "--max-val-samples", "4"])
    resume_path = output_dir / "last_tinyppg_artifact_detector.pth"
    if RESUME_FROM_LAST and resume_path.exists() and not smoke:
        cmd.extend(["--resume", str(resume_path)])

    print("\nTraining TinyPPG artifact detector at 25 Hz.")
    print("Input windows: TinyPPG 64 Hz labels are resampled 1920 -> 750 samples.")
    result = subprocess.run(cmd, cwd=HR_ROOT)
    if result.returncode == 0:
        print(f"\nTinyPPG checkpoint for HR pipeline:\n{output_dir / 'best_tinyppg_artifact_detector.pth'}")
    return int(result.returncode)


def ask_path(prompt: str, default: Path) -> Path:
    if not ASK_IN_TERMINAL:
        return default
    value = input(f"{prompt}\nDefault: {default}\nPath: ").strip().strip('"')
    return Path(value) if value else default


def ask_int(prompt: str, default: int) -> int:
    if not ASK_IN_TERMINAL:
        return int(default)
    value = input(f"{prompt} [{default}]: ").strip()
    return int(value) if value else int(default)


def ask_yes_no(prompt: str, default: bool) -> bool:
    if not ASK_IN_TERMINAL:
        return bool(default)
    suffix = "Y/n" if default else "y/N"
    value = input(f"{prompt} [{suffix}]: ").strip().lower()
    if not value:
        return default
    return value.startswith("y")


if __name__ == "__main__":
    raise SystemExit(main())
