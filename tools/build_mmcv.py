"""Build the local PET-DINO MMCV CUDA wheel.

Run this from an x64 Visual Studio developer shell with the required CUDA
toolkit available on PATH. The source is read from ``externals/mmcv`` and a
temporary copy is patched for Python 3.13+ before building.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


EXPECTED_MMCV_VERSION = "2.1.0"


def _read_version(source: Path) -> str:
    version_file = source / "mmcv" / "version.py"
    match = re.search(
        r"__version__\s*=\s*['\"]([^'\"]+)['\"]",
        version_file.read_text(encoding="utf-8"),
    )
    if match is None:
        raise SystemExit(f"MMCV version을 읽을 수 없습니다: {version_file}")
    return match.group(1)


def _patch_setup_for_python313(setup_file: Path) -> None:
    """Patch MMCV's setup.py exec/locals pattern in the build copy."""
    code = setup_file.read_text(encoding="utf-8")
    old_exec = "exec(compile(f.read(), version_file, 'exec'))"
    new_exec = (
        "namespace = {}\n"
        "        exec(compile(f.read(), version_file, 'exec'), namespace)"
    )

    if old_exec in code:
        code = code.replace(old_exec, new_exec, 1)
    if "return locals()['__version__']" in code:
        code = code.replace(
            "return locals()['__version__']",
            "return namespace['__version__']",
            1,
        )

    setup_file.write_text(code, encoding="utf-8")


def main() -> None:
    if not shutil.which("cl") or not shutil.which("nvcc"):
        raise SystemExit(
            "Run this script in an x64 MSVC developer shell with CUDA on PATH."
        )

    root = Path(__file__).resolve().parents[1]
    source = root / "externals" / "mmcv"
    if not (source / "setup.py").is_file():
        raise SystemExit(f"externals/mmcv 소스를 찾을 수 없습니다: {source}")

    version = _read_version(source)
    if version != EXPECTED_MMCV_VERSION:
        raise SystemExit(
            f"PET-DINO용 MMCV는 {EXPECTED_MMCV_VERSION}이 필요하지만 "
            f"externals/mmcv는 {version}입니다. "
            f"MMCV source를 v{EXPECTED_MMCV_VERSION}로 checkout하세요."
        )

    build = root / ".mmcv-build"
    build.mkdir(exist_ok=True)
    build_source = build / f"mmcv-{EXPECTED_MMCV_VERSION}"
    if build_source.exists():
        shutil.rmtree(build_source)
    shutil.copytree(
        source,
        build_source,
        ignore=shutil.ignore_patterns(".git", "build", "dist", "*.egg-info"),
    )

    # Python 3.13+ no longer exposes exec() locals through locals().
    _patch_setup_for_python313(build_source / "setup.py")

    tools = build / "tools"
    pip = [sys.executable, "-m", "pip"]
    subprocess.run(
        [
            *pip,
            "install",
            "--target",
            str(tools),
            "--upgrade",
            "setuptools==80.9.0",
            "wheel==0.45.1",
            "ninja==1.11.1.4",
        ],
        check=True,
    )

    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(tools),
        PATH=str(tools / "bin") + os.pathsep + env["PATH"],
        DISTUTILS_USE_SDK="1",
        MMCV_WITH_OPS="1",
        FORCE_CUDA="1",
        CL="/utf-8 /bigobj",
    )
    env.setdefault("MAX_JOBS", "4")

    wheels = build / "wheels"
    wheels.mkdir(exist_ok=True)
    subprocess.run(
        [
            *pip,
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "-w",
            str(wheels),
            ".",
        ],
        cwd=build_source,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
