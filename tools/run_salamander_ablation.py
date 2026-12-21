"""SAM 3.1 body masks and a four-way frozen-validation ablation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--baseline-output", type=Path, default=Path("/workspace/outputs/baseline"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/salamander_ablation"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/workspace/models/sam3.1_multiplex.pt"))
    parser.add_argument("--sam-python", type=Path, default=Path("/config/home/.venvs/sam3/bin/python"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    from salamander.pipeline import run

    run(args.data_root, args.baseline_output, args.output, args.checkpoint, args.sam_python,
        batch_size=args.batch_size, compile_model=args.compile)


if __name__ == "__main__":
    main()
