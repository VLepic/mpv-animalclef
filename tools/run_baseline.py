"""Extract, evaluate and inspect MegaDescriptor, or score a test submission."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline.features import FeatureConfig, extract_embeddings, read_metadata, write_json  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["extract", "run", "score"]:
        cmd = commands.add_parser(name)
        cmd.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
        if name in ["extract", "run"]:
            cmd.add_argument("--output", type=Path, default=Path("/workspace/outputs/baseline"))
            cmd.add_argument("--batch-size", type=int, default=16)
            cmd.add_argument("--workers", type=int, default=8)
            cmd.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
        if name == "run":
            cmd.add_argument("--seed", type=int, default=2026)
        if name == "score":
            cmd.add_argument("--predictions", type=Path, required=True)
            cmd.add_argument("--ground-truth", type=Path, required=True, help="Independent truth, never sample_submission.csv")
            cmd.add_argument("--output", type=Path, help="Optional JSON result file")
    args = parser.parse_args(argv)
    if args.command == "run":
        from baseline.pipeline import run

        run(args.data_root, args.output, batch_size=args.batch_size, workers=args.workers, precision=args.precision, seed=args.seed)
    elif args.command == "extract":
        metadata, _ = read_metadata(args.data_root)
        extract_embeddings(metadata, args.data_root, args.output, config=FeatureConfig(precision=args.precision), batch_size=args.batch_size, workers=args.workers)
    else:
        from baseline.evaluation import score_submission

        metadata, sample = read_metadata(args.data_root)
        score = score_submission(args.predictions, args.ground_truth, metadata, sample, args.data_root)
        if args.output:
            write_json(args.output, score)
        print(json.dumps(score, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
