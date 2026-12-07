"""Running programs inside nodes: the launch command line and exit codes.

Shared by sim/swarm and the benchmark drivers in bench/.
"""
from pathlib import Path

import cgroup
import rdt

LAUNCH = Path(__file__).resolve().parent / "build" / "launch"


def launch_argv(topo, n, cmd):
    """argv that runs cmd in node n: its network namespace, its cgroup, the configured slice."""
    argv = [str(LAUNCH), "-n", n["ns"], "-c", str(cgroup.SWARM / n["ns"])]
    if n.get("rdt"):
        argv += ["-r", str(rdt.group_dir(n["rdt"]))]
    if topo["cpu"]["slice_us"]:
        argv += ["-s", str(topo["cpu"]["slice_us"])]
    return argv + ["--", *[str(c) for c in cmd]]


def exit_code(rc):
    """subprocess returncode -> shell convention: killed by signal N is 128 + N."""
    return 128 - rc if rc < 0 else rc
