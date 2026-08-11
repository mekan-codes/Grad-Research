from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def test_smoke_pipeline_runs(tmp_path: Path, tinyppg_temp_checkpoint: tuple[Path, Path]) -> None:
    root = Path(__file__).resolve().parents[1]
    _, checkpoint = tinyppg_temp_checkpoint
    config_path = tmp_path / "smoke_test_with_temp_tinyppg.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"inherits: '{(root / 'configs' / 'smoke_test.yaml').as_posix()}'",
                "",
                "tinyppg:",
                f"  checkpoint_path: '{checkpoint.as_posix()}'",
            ]
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "smoke_run"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_loso_experiment.py",
            "--config",
            str(config_path),
            "--smoke-only",
            "--max-folds",
            "1",
            "--output-dir",
            str(output_dir),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (output_dir / "summary.md").exists()
    assert (output_dir / "fold_summary.csv").exists()
    assert (output_dir / "fold_S1" / "metrics" / "comparison.json").exists()
    assert not (output_dir / "fold_S1" / "checkpoints" / "tinyppg_cropped").exists()

    comparison = json.loads((output_dir / "fold_S1" / "metrics" / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["same_hr_checkpoint_for_raw_and_cleaned"] is True
    assert comparison["hr_model_training"] == "raw_ppg_only"
    assert comparison["tinyppg_usage"] == "test_time_cleaning_only"
