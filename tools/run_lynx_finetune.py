"""Gallery-only MegaDescriptor fine-tuning; --detach survives SSH disconnection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--baseline-output", type=Path, default=Path("/workspace/outputs/baseline"))
    parser.add_argument("--animal-output", type=Path, default=Path("/workspace/outputs/animal_sam_ablation"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/lynx_finetune"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--final-all-train", action="store_true", help="Refit the already validated recipe on all labelled lynxes")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 4 or args.batch_size % 2 or args.accumulation < 1 or args.workers < 0:
        parser.error("Invalid epoch, patience, balanced batch, accumulation or worker configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        if os.name != "posix":
            parser.error("Detached training runs inside the Linux container")
        metadata = args.output / "runner.json"
        if metadata.exists():
            previous = json.loads(metadata.read_text())
            cmdline = Path(f"/proc/{previous['pid']}/cmdline")
            if cmdline.exists() and b"run_lynx_finetune.py" in cmdline.read_bytes():
                print("LYNX_FINETUNE_ALREADY_RUNNING", previous["pid"])
                return 0
        command = [sys.executable, "-u", str(Path(__file__).resolve()), *[x for x in sys.argv[1:] if x != "--detach"]]
        (args.output / "exit_code.txt").unlink(missing_ok=True)
        (args.output / "status.json").write_text(json.dumps({"stage": "starting_final_all_train" if args.final_all_train else "starting"})+"\n")
        with (args.output / "training.log").open("a", buffering=1) as log:
            child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        metadata.write_text(json.dumps({"pid": child.pid, "session_id": child.pid,
            "log": str(args.output / "training.log"), "ssh_independent": True}, indent=2)+"\n")
        print("LYNX_FINETUNE_DETACHED", child.pid, args.output)
        return 0
    from baseline.features import write_json
    from lynx_finetune.core import AlreadyRunningError, Config
    from lynx_finetune.pipeline import run
    if args.final_all_train:
        from lynx_finetune.final_fit import run as final_run

    try:
        if args.final_all_train:
            result = final_run(args.data_root, args.baseline_output, args.animal_output, args.output)
        else:
            result = run(args.data_root, args.baseline_output, args.animal_output, args.output,
                config=Config(epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                    accumulation=args.accumulation, workers=args.workers))
        write_json(args.output / "status.json", {"stage": "complete", "best_epoch": result["best_epoch"],
            "holdout_ari": result["variants"]["finetuned"]["ari"], "selected_by_tuning": result["selected_by_tuning"]})
        (args.output / "exit_code.txt").write_text("0\n")
        print("LYNX_FINETUNE_COMPLETE", json.dumps({k: v["ari"] for k, v in result["variants"].items()}), flush=True)
        return 0
    except AlreadyRunningError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except Exception as exc:
        write_json(args.output / "status.json", {"stage": "failed", "error": str(exc)})
        (args.output / "exit_code.txt").write_text("1\n")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
