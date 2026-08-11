from __future__ import annotations

import subprocess
from pathlib import Path


GRAD_ROOT = Path(__file__).resolve().parents[1]
HR_ROOT = GRAD_ROOT / "HEART-RATE-ESTIMATION-MODEL"
PYTHON = HR_ROOT / ".venv" / "Scripts" / "python.exe"

# Edit these values, then press Run. No path typing is needed.
ASK_IN_TERMINAL = False
TINYPPG_DIR = GRAD_ROOT / "Tiny-PPG-master"
TINYPPG_CHECKPOINT = GRAD_ROOT / "tiny_ppg" / "checkpoints" / "best_tinyppg_artifact_detector.pth"
EVAL_OUTPUT = GRAD_ROOT / "tiny_ppg" / "checkpoints" / "artifact_eval_metrics.json"


def main() -> int:
    tinyppg_dir = ask_path("Tiny-PPG-master folder", TINYPPG_DIR)
    checkpoint = ask_path("TinyPPG checkpoint", TINYPPG_CHECKPOINT)
    output = ask_path("Evaluation JSON output", EVAL_OUTPUT)
    cmd = [
        str(PYTHON),
        str(HR_ROOT / "scripts" / "evaluate_tinyppg_artifact_detector.py"),
        "--tinyppg-dir",
        str(tinyppg_dir),
        "--checkpoint",
        str(checkpoint),
        "--split",
        "val",
        "--target-length",
        "750",
        "--thresholds",
        "0.3,0.5,0.7,0.9,0.95,0.98,0.995",
        "--output",
        str(output),
    ]
    print("\nEvaluating TinyPPG artifact detector on labeled TinyPPG/PPG-DaLiA segmentation labels.")
    return int(subprocess.run(cmd, cwd=HR_ROOT).returncode)


def ask_path(prompt: str, default: Path) -> Path:
    if not ASK_IN_TERMINAL:
        return default
    value = input(f"{prompt}\nDefault: {default}\nPath: ").strip().strip('"')
    return Path(value) if value else default


if __name__ == "__main__":
    raise SystemExit(main())
