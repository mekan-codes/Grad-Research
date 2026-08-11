from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = ROOT / "HEART-RATE-ESTIMATION-MODEL"
TINYPPG_DIR = ROOT / "Tiny-PPG-master"
OUTPUT_DIR = ROOT / "tiny_ppg" / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TinyPPG artifact detector in Colab.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true", help="Resume from last_tinyppg_artifact_detector.pth if present.")
    parser.add_argument("--smoke-only", action="store_true", help="Run one tiny batch to verify the setup.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(HR_ROOT / "scripts" / "train_tinyppg_artifact_detector.py"),
        "--tinyppg-dir",
        str(TINYPPG_DIR),
        "--output-dir",
        str(OUTPUT_DIR),
        "--epochs",
        "1" if args.smoke_only else str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--target-hz",
        "25",
        "--window-sec",
        "30",
        "--target-length",
        "750",
        "--kernel-sizes",
        "31,15,7",
        "--log-every-batches",
        "5",
        "--device",
        "auto",
    ]
    if args.smoke_only:
        cmd.extend(["--max-train-batches", "1", "--max-val-batches", "1", "--max-train-samples", "8", "--max-val-samples", "4"])
    resume_path = OUTPUT_DIR / "last_tinyppg_artifact_detector.pth"
    if args.resume and resume_path.exists() and not args.smoke_only:
        cmd.extend(["--resume", str(resume_path)])
    print("Training TinyPPG at 25 Hz in Colab.")
    print("Output:", OUTPUT_DIR)
    return int(subprocess.run(cmd, cwd=HR_ROOT).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
