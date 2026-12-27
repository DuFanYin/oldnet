"""Running programs inside nodes: the command line of launch (launch.c) and exit codes; the burners (burn.c, each
started in its cgroup through launch). Both are built by CMake (emulator/CMakeLists.txt) into build/."""
import subprocess
import time
from pathlib import Path

from common import BUILD, built
from emulator import cgroup, rdt

HERE = Path(__file__).resolve().parent
LAUNCH = BUILD / "launch"
BURN = BUILD / "burn"


def need():
    """Ends the process unless launch and burn are built from their sources as they are."""
    for exe in (LAUNCH, BURN):
        built(exe, HERE / f"{exe.name}.c")


def argv(cluster, n, cmd):
    """argv that runs cmd in node n: its network namespace, its cgroup, the configured slice."""
    argv = [str(LAUNCH), "-n", n["ns"], "-c", str(cgroup.NODES / n["ns"])]
    if n.get("rdt"):
        argv += ["-r", str(rdt.group_dir(n["rdt"]))]
    if cluster["cpu"]["slice_us"]:
        argv += ["-s", str(cluster["cpu"]["slice_us"])]
    return argv + ["--", *[str(c) for c in cmd]]


def exit_code(rc):
    """subprocess returncode -> shell convention: killed by signal N is 128 + N."""
    return 128 - rc if rc < 0 else rc


def burners_on(cpus, wait=2.0):
    """A burner (burn.c) on each of cpus, each in nodes/burn<cpu>: cpu.idle 1 beside the nodes' cgroups, so
    that a node takes the thread from it at once and it gets no share against them (in the container's
    own cgroup it got half a thread against them). It keeps the core from clocking down while the nodes
    on it sleep through their padding. Each starts in its cgroup (launch -c moves itself there and execs
    burn, so that no burner ever runs elsewhere) and sets SCHED_IDLE and its CPU itself before it spins.
    Returns their processes once every one is in its cgroup and running (RuntimeError otherwise)."""
    procs, dirs = {}, {}
    for c in cpus:
        d = dirs[c] = cgroup.make(*cgroup.burner_settings(c))
        procs[c] = subprocess.Popen([str(LAUNCH), "-c", str(d), "--", str(BURN), str(c)],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
    end = time.monotonic() + wait
    waiting = set(procs)
    while waiting and time.monotonic() < end:
        waiting = {c for c in waiting if procs[c].poll() is None and procs[c].pid not in cgroup.procs(dirs[c])}
        time.sleep(0.01)
    time.sleep(0.05)            # one that could not set SCHED_IDLE or its CPU ends at once
    bad = sorted(waiting | {c for c, p in procs.items() if p.poll() is not None})
    if bad:
        raise RuntimeError(f"burners on CPUs {bad} did not start in their cgroups")
    return list(procs.values())
