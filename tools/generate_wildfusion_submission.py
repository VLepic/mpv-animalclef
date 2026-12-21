"""Export WildFusion lynxes and preserve the best existing methods for other species."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    from lynx_experiments.submission import run

    run(args.destination, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
