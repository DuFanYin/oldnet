"""The emulator: nodes as network namespaces and cgroups on one host, their memory bandwidth and L3
capped with resctrl, links shaped with tc netem, a time dilation (docs/emulator.md).

Run `uv run -m emulator <command>` (emulator/__main__.py); experiments bring it up and down in their own process
(emulator/lifecycle.py, emulated()).
"""
import functools
import os
import subprocess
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


def device_lines(device, host_ghz=None, core=True):
    """A device's lines of a run's plan and the network's, by first word: model-info --device (device/spec.h,
    device/network.h), the one source of the numbers a node is charged by and of its link. host_ghz: the clock the
    run's host cores hold (None: the one its core costs were measured at); core False: its core not charged.
    ValueError, naming the devices, if none has that name."""
    exe = BUILD / "model-info"
    if not exe.exists():
        sys.exit(f"{exe} is missing: build it with cmake --build build (README.md)")
    cmd = [str(exe), "--device", device] + (["--host-ghz", repr(host_ghz)] if host_ghz else []) + \
        ([] if core else ["--no-core"])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise ValueError(r.stderr.strip())
    return {line.split()[0]: line for line in r.stdout.splitlines()}


@functools.cache
def system_link():
    """the link a node has unless a config gives its own (emulator/network.py's shape): the network's"""
    v = {k: float(line.split()[1]) for k, line in device_lines("host").items() if k.startswith("link_")}
    return {"up": f"{v['link_up_mbit']:g}mbit", "down": f"{v['link_down_mbit']:g}mbit",
            "delay": f"{v['link_delay_ms']:g}ms", "jitter": f"{v['link_jitter_ms']:g}ms",
            "loss": f"{v['link_loss'] * 100:g}%"}
