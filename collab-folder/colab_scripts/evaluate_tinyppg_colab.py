from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = ROOT / "HEART-RATE-ESTIMATION-MODEL"
TINYPPG_DIR = ROOT / "Tiny-PPG-master"
CHECKPOINT = ROOT / "tiny_ppg" / "checkpoints" / "best_tinyppg_artifact_detector.pth"
OUTPUT = ROOT / "tiny_ppg" / "checkpoints" / "artifact_eval_metrics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TinyPPG artifact detector in Colab.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--output", default=str(OUTPUT))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cmd = [
        sys.executable,
        str(HR_ROOT / "scripts" / "evaluate_tinyppg_artifact_detector.py"),
        "--tinyppg-dir",
        str(TINYPPG_DIR),
        "--checkpoint",
        str(Path(args.checkpoint)),
        "--split",
        str(args.split),
        "--target-length",
        "750",
        "--thresholds",
        "0.3,0.5,0.7,0.9,0.95,0.98,0.995",
        "--output",
        str(Path(args.output)),
        "--device",
        "auto",
    ]
    print("Evaluating TinyPPG checkpoint:", args.checkpoint)
    return int(subprocess.run(cmd, cwd=HR_ROOT).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
