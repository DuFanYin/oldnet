"""The emulator: nodes as network namespaces and cgroups on one host, their memory bandwidth and L3
capped with resctrl, links shaped with tc netem, a time dilation (docs/emulator.md).

Run from the repository's root: `uv run -m emulator <command>` (emulator/__main__.py), and experiments that
use it through emulator.harness.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "runs" / "emulator-up"  # what is up (active.json) and each config's last bring-up
ACTIVE = STATE / "active.json"
CG_OK = STATE / ".cg-ok"        # cginit --test: a new docker exec creates it to show docker exec still works


def need_root(prog):
    if os.geteuid() != 0:
        sys.exit(f"{prog}: needs root: run it with docker exec -u root oldnet ...")


def give_back(*paths):
    """Run as root, leave paths (directories with all they hold) to the repository's owner, so that
    the host user can change and remove them; nothing otherwise."""
    if os.geteuid() != 0:
        return
    owner = ROOT.stat()
    for p in map(Path, paths):
        for q in [p, *(p.rglob("*") if p.is_dir() else [])]:
            os.chown(q, owner.st_uid, owner.st_gid)
