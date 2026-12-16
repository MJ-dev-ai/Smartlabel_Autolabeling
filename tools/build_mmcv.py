"""Build the PET-DINO CUDA wheel from an x64 Visual Studio developer shell."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlretrieve


def main():
    if not shutil.which("cl") or not shutil.which("nvcc"):
        raise SystemExit("Run in an x64 MSVC developer shell with CUDA 12.8 on PATH.")

    build = Path(__file__).resolve().parents[1] / ".mmcv-build"
    build.mkdir(exist_ok=True)
    archive = build / "mmcv-2.1.0.tar.gz"
    if not archive.exists():
        urlretrieve("https://files.pythonhosted.org/packages/source/m/mmcv/mmcv-2.1.0.tar.gz", archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != "d387bcab66b467479b6660310e23746cfc79c6e57acf04094680adb499a5cd3f":
        raise SystemExit(f"Invalid MMCV source checksum in {archive}")
    with tarfile.open(archive) as source:
        source.extractall(build, filter="data")

    # Python 3.13 no longer shares implicit locals between exec() and locals().
    src = build / "mmcv-2.1.0"
    setup = src / "setup.py"
    code = setup.read_text(encoding="utf-8")
    code = code.replace("exec(compile(f.read(), version_file, 'exec'))",
                        "namespace = {}\n        exec(compile(f.read(), version_file, 'exec'), namespace)")
    setup.write_text(code.replace("return locals()['__version__']", "return namespace['__version__']"),
                     encoding="utf-8")

    # Keep pkg_resources available to setup.py without downgrading the app environment.
    tools = build / "tools"
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "install", "--target", str(tools), "--upgrade",
                    "setuptools==80.9.0", "wheel==0.45.1", "ninja==1.11.1.4"], check=True)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(tools), PATH=str(tools / "bin") + os.pathsep + env["PATH"],
               DISTUTILS_USE_SDK="1", MMCV_WITH_OPS="1", FORCE_CUDA="1", CL="/utf-8 /bigobj")
    env.setdefault("MAX_JOBS", "4")
    subprocess.run([*pip, "wheel", "--no-deps", "--no-build-isolation", "--no-index",
                    "-w", str(build / "wheels"), "."], cwd=src, env=env, check=True)


if __name__ == "__main__":
    main()
