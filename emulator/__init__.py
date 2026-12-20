"""The emulator: nodes as network namespaces and cgroups on one host, their memory bandwidth and L3
capped with resctrl, links shaped with tc netem, a time dilation (docs/emulator.md).

Run `uv run -m emulator <command>` (emulator/__main__.py); experiments bring it up and down in their own process
(emulator/lifecycle.py, emulated()).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"          # what CMake builds: the C++, and the emulator's programs in C
STATE = ROOT / "runs" / "emulator-up"  # what is up (active.json) and each config's last bring-up
ACTIVE = STATE / "active.json"
CG_OK = STATE / ".cg-ok"        # cginit --test: a new docker exec creates it to show docker exec still works


def need_root(prog):
    if os.geteuid() != 0:
        sys.exit(f"{prog}: needs root: run it with docker exec -u root oldnet ...")


def built(exe, src):
    """exe, a program CMake builds from src; ends the process if it is missing or older than src."""
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        sys.exit(f"{exe} is missing or older than {src}: build it with cmake --build build (README.md)")
    return exe
