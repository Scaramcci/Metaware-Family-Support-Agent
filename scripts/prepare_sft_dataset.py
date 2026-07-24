from __future__ import annotations

import argparse
import json
from pathlib import Path

from metaware.training.data import build_sft_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.1-ai-reviewed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/training/metaware-sft-v0.1.1-v3-n1200",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed-train-size", type=int, default=1200)
    args = parser.parse_args()
    print(
        json.dumps(
            build_sft_dataset(
                args.release_dir,
                args.output_dir,
                seed=args.seed,
                mixed_train_size=args.mixed_train_size,
            ),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
