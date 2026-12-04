"""Build the optional C physics accelerator (sim/_fast_c_sim.so / .dll).

Usage:
    python scripts/build_fast_sim.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "sim" / "fast_c_sim.c"
EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
DST = REPO_ROOT / "sim" / f"_fast_c_sim{EXT}"


def build() -> Path:
    cc = shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("No gcc or clang compiler found on PATH; pure-Python simulator will be used.")
    cmd = [cc, "-O3", "-shared"]
    if sys.platform != "win32":
        cmd += ["-fPIC", "-march=native"]
    cmd += [str(SRC), "-o", str(DST)]
    if sys.platform != "win32":
        cmd.append("-lm")
    print(f"[build_fast_sim] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[build_fast_sim] built {DST} ({DST.stat().st_size} bytes)", flush=True)
    return DST


if __name__ == "__main__":
    build()
