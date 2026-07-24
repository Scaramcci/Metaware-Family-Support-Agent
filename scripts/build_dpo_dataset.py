from __future__ import annotations

import argparse
import json
from pathlib import Path

from metaware.training.preferences import build_preference_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data/training/metaware-sft-v0.1.1-v3-n1200",
    )
    parser.add_argument(
        "--parent-artifact",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts/phase8/phase8-qwen3-4b-main-v4-seed42",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data/preferences/metaware-dpo-v0.1.0-ai-reviewed",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build_preference_dataset(
                args.sft_dir,
                args.parent_artifact,
                args.output_dir,
            ),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
