"""Export a new CSV: variant D for salamanders, original baseline for all others."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--baseline-output", type=Path, default=Path("/workspace/outputs/baseline"))
    parser.add_argument("--ablation-output", type=Path, default=Path("/workspace/outputs/salamander_ablation"))
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    from salamander.submission import run

    run(args.data_root, args.baseline_output, args.ablation_output, args.destination, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
