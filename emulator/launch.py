"""Running programs inside nodes: the command line of launch (launch.c) and exit codes."""
import subprocess
from pathlib import Path

from emulator import cgroup, give_back, rdt

SRC = Path(__file__).resolve().parent / "launch.c"
LAUNCH = SRC.parent / "build" / "launch"


def build():
    """Compile launch if it is missing or older than its source."""
    if not LAUNCH.exists() or LAUNCH.stat().st_mtime < SRC.stat().st_mtime:
        LAUNCH.parent.mkdir(exist_ok=True)
        subprocess.run(["cc", "-O2", "-Wall", "-o", str(LAUNCH), str(SRC)], check=True)
        give_back(LAUNCH.parent)


def argv(topo, n, cmd):
    """argv that runs cmd in node n: its network namespace, its cgroup, the configured slice."""
    argv = [str(LAUNCH), "-n", n["ns"], "-c", str(cgroup.NODES / n["ns"])]
    if n.get("rdt"):
        argv += ["-r", str(rdt.group_dir(n["rdt"]))]
    if topo["cpu"]["slice_us"]:
        argv += ["-s", str(topo["cpu"]["slice_us"])]
    return argv + ["--", *[str(c) for c in cmd]]


def exit_code(rc):
    """subprocess returncode -> shell convention: killed by signal N is 128 + N."""
    return 128 - rc if rc < 0 else rc
