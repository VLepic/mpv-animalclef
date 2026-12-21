"""Install the pinned SAM/LightGlue additions inside the running Linux container."""

import os
from pathlib import Path
import site
import subprocess
import sys
import venv


def main():
    if os.name != "posix":
        raise SystemExit("Run this script inside the Linux MPV container")
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-r", str(root/"requirements-salamander.txt")], check=True)
    target = Path("/config/home/.venvs/sam3")
    venv.EnvBuilder(system_site_packages=True, with_pip=True).create(target)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    packages = target/"lib"/version/"site-packages"
    # A nested venv otherwise sees system packages, not the parent /opt/venv.
    (packages/"mpv-shared.pth").write_text(site.getsitepackages()[0]+"\n")
    python = target/"bin/python"
    subprocess.run([str(python), "-m", "pip", "install", "--no-deps", "numpy==1.26.4",
        "opencv-python-headless==4.11.0.86", "ftfy==6.1.1", "einops==0.8.1", "setuptools==80.9.0",
        "https://github.com/facebookresearch/sam3/archive/eef6839bcfc3458dd52ea80535dc6bd62aea86b1.zip"], check=True)
    subprocess.run([str(python), "-c", "from sam3.model.sam3_image_processor import Sam3Processor; print('SAM31_RUNTIME_READY')"], check=True)
    print("Place authorized weights at /workspace/models/sam3.1_multiplex.pt")


if __name__ == "__main__":
    main()
