"""The emulator: nodes as network namespaces and cgroups on one host, their memory bandwidth and L3
capped with resctrl, links shaped with tc netem, a time dilation (docs/emulator.md).

Run `uv run -m emulator <command>` (src/emulator/__main__.py), and experiments that use it through
emulator.harness.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"          # what CMakeLists.txt builds: the C++, and the emulator's programs in C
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


def give_back(*paths):
    """Run as root, leave paths (directories with all they hold) to the repository's owner, so that
    the host user can change and remove them; nothing otherwise."""
    if os.geteuid() != 0:
        return
    owner = ROOT.stat()
    for p in map(Path, paths):
        for q in [p, *(p.rglob("*") if p.is_dir() else [])]:
            os.chown(q, owner.st_uid, owner.st_gid)


def runs_dir(path):
    """path, a directory, made with whatever parents it lacks; run as root, every directory made here is left to
    the repository's owner (not those that were there before). Returns path."""
    path = Path(path)
    made, p = [], path
    while not p.exists():
        made.append(p)
        p = p.parent
    for d in reversed(made):
        try:
            d.mkdir()
        except FileExistsError:         # another process made it meanwhile
            continue
        give_back(d)
    return path


def new_run_dir(parent, pattern):
    """A new directory under parent (made with runs_dir), named time.strftime(pattern) for now; when that name is
    taken (a run started in the same second as another), the next second's. Left to the repository's owner."""
    runs_dir(parent)
    while True:
        d = Path(parent) / time.strftime(pattern)
        try:
            d.mkdir()
        except FileExistsError:
            time.sleep(1.0 - time.time() % 1.0 + 0.01)
            continue
        give_back(d)
        return d


def git_version(repo, dirty=True):
    """The commit of a git tree: `git describe` (a tag if there is one, the commit's 7 hex digits, -dirty if it has
    uncommitted changes), or with dirty False the commit's 7 hex digits alone; None if git cannot tell. Run as root
    on a tree owned by the host user, hence safe.directory."""
    args = ["describe", "--always", "--dirty", "--abbrev=7"] if dirty else ["rev-parse", "--short=7", "HEAD"]
    p = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args], capture_output=True, text=True)
    return p.stdout.strip() or None
