"""SAM 3.1 background removal for lynxes/turtles on the original validation."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animal_ablation.data import DATASETS  # noqa: E402
from animal_ablation.pipeline import run  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--baseline-output", type=Path, default=Path("/workspace/outputs/baseline"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/animal_sam_ablation"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/workspace/models/sam3.1_multiplex.pt"))
    parser.add_argument("--sam-python", type=Path, default=Path("/config/home/.venvs/sam3/bin/python"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wait-for-segmentation", action="store_true", help="Reuse one already-running segmentation job; do not start another")
    args = parser.parse_args()
    run(args.data_root, args.baseline_output, args.output, args.checkpoint, args.sam_python,
        datasets=args.datasets, batch_size=args.batch_size, workers=args.workers,
        wait_for_segmentation=args.wait_for_segmentation)
