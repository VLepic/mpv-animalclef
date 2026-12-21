"""Run WildFusion, then the stronger-augmentation experiment independently of SSH."""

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
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--only", choices=["wildfusion", "strong"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/lynx_experiments"
    output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        if os.name != "posix":
            parser.error("Run inside the Linux container")
        metadata = output / "runner.json"
        if metadata.exists():
            previous = json.loads(metadata.read_text())
            cmd = Path(f"/proc/{previous['pid']}/cmdline")
            if cmd.exists() and b"run_lynx_experiments.py" in cmd.read_bytes():
                print("EXPERIMENTS_ALREADY_RUNNING", previous["pid"])
                return 0
        (output / "exit_code.txt").unlink(missing_ok=True)
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            *[v for v in sys.argv[1:] if v != "--detach"],
        ]
        with (output / "runner.log").open("a", buffering=1) as log:
            child = subprocess.Popen(
                command,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        metadata.write_text(
            json.dumps(
                {
                    "pid": child.pid,
                    "session_id": child.pid,
                    "ssh_independent": True,
                    "sequence": [args.only] if args.only else ["wildfusion", "strong"],
                },
                indent=2,
            )
            + "\n"
        )
        print("LYNX_EXPERIMENTS_DETACHED", child.pid, output)
        return 0
    import fcntl
    from baseline.features import write_json

    with (output / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another experiment runner owns this directory")
            return 3
        failures = {}
        completed = {}
        for phase in [args.only] if args.only else ["wildfusion", "strong"]:
            write_json(output / "status.json", {"stage": "running", "phase": phase})
            try:
                if phase == "wildfusion":
                    from lynx_experiments.wildfusion import run
                else:
                    from lynx_experiments.strong import run
                completed[phase] = run()
            except Exception as exc:
                failures[phase] = str(exc)
                traceback.print_exc()
                folder = root / (
                    "outputs/lynx_wildfusion"
                    if phase == "wildfusion"
                    else "outputs/lynx_strong_augmentation"
                )
                folder.mkdir(parents=True, exist_ok=True)
                write_json(
                    folder / "status.json", {"stage": "failed", "error": str(exc)}
                )
        write_json(
            output / "status.json",
            {
                "stage": "failed" if failures else "complete",
                "completed": list(completed),
                "failures": failures,
            },
        )
        (output / "exit_code.txt").write_text("1\n" if failures else "0\n")
        if not failures:
            print("LYNX_REQUESTED_EXPERIMENTS_COMPLETE", list(completed), flush=True)
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
