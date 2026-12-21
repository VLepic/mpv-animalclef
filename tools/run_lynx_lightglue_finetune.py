"""Run gallery-only LightGlue fine-tuning independently of the SSH connection."""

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
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/lynx_lightglue_finetune"
    output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        if os.name != "posix":
            parser.error("Run inside the Linux GPU container")
        runner = output / "runner.json"
        if runner.exists():
            previous = json.loads(runner.read_text())
            cmd = Path(f"/proc/{previous['pid']}/cmdline")
            if cmd.exists() and b"run_lynx_lightglue_finetune.py" in cmd.read_bytes():
                print("LIGHTGLUE_ALREADY_RUNNING", previous["pid"])
                return 0
        (output / "exit_code.txt").unlink(missing_ok=True)
        with (output / "runner.log").open("a", buffering=1) as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    *[x for x in sys.argv[1:] if x != "--detach"],
                ],
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        runner.write_text(
            json.dumps(
                {"pid": child.pid, "session_id": child.pid, "ssh_independent": True},
                indent=2,
            )
            + "\n"
        )
        print("LIGHTGLUE_FINETUNE_DETACHED", child.pid, output)
        return 0
    from lynx_lightglue.pipeline import run

    try:
        run(smoke_only=args.smoke_only)
        (output / "exit_code.txt").write_text("0\n")
        return 0
    except Exception:
        traceback.print_exc()
        (output / "exit_code.txt").write_text("1\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
