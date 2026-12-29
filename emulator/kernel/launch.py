"""Running programs inside nodes: the command line of launch (launch.c) and exit codes; the burners (burn.c, each
started in its cgroup through launch). Both are built by CMake (emulator/CMakeLists.txt) into build/."""

import functools
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from common import BUILD, built
from emulator.cluster.cluster import Cluster, Node
from emulator.kernel import AT_ONCE, cgroup, rdt

HERE = Path(__file__).resolve().parent
LAUNCH = BUILD / "launch"
BURN = BUILD / "burn"


def need() -> None:
    """Ends the process unless launch and burn are built from their sources as they are."""
    for exe in (LAUNCH, BURN):
        built(exe, HERE / f"{exe.name}.c")


def argv(cluster: Cluster, n: Node, cmd: Iterable[object]) -> list[str]:
    """argv that runs cmd in node n: its network namespace, its cgroup, the configured slice."""
    argv = [str(LAUNCH), "-n", n.ns, "-c", str(cgroup.NODES / n.ns)]
    if n.rdt:
        argv += ["-r", str(rdt.group_dir(n.rdt))]
    if cluster.cpu.slice_us:
        argv += ["-s", str(cluster.cpu.slice_us)]
    return argv + ["--", *[str(c) for c in cmd]]


class Entries:
    """The programs one process starts in the nodes, by launch, let in AT_ONCE at a time: the next is started once
    enough of those before it have left launch for the program they are to be (its name changes as it does). However
    many nodes begin at once, so few of them are at the cgroups' lock."""

    WITHIN_S = 30.0

    def __init__(self) -> None:
        self.entering: list[subprocess.Popen[bytes]] = []
        self.lock = threading.Lock()

    def start(self, popen: Callable[[], subprocess.Popen[bytes]]) -> subprocess.Popen[bytes]:
        """what popen starts, started when there is room"""
        with self.lock:
            end = time.monotonic() + self.WITHIN_S
            while len(self.entering) >= AT_ONCE:
                self.entering = [p for p in self.entering if self.is_entering(p)]
                if len(self.entering) < AT_ONCE:
                    break
                if time.monotonic() > end:
                    raise RuntimeError(
                        f"{len(self.entering)} programs have not got into their nodes in {self.WITHIN_S:g} s"
                    )
                time.sleep(0.002)
            p = popen()
            self.entering.append(p)
            return p

    @staticmethod
    def is_entering(p: subprocess.Popen[bytes]) -> bool:
        try:
            return p.poll() is None and Path(f"/proc/{p.pid}/comm").read_text().strip() == LAUNCH.name
        except OSError:
            return False


def exit_code(rc: int) -> int:
    """subprocess returncode -> shell convention: killed by signal N is 128 + N."""
    return 128 - rc if rc < 0 else rc


def run_apart(argv: Sequence[str]) -> subprocess.Popen[bytes]:
    """a program that hears and says nothing, in a session of its own"""
    return subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def burners_on(cpus: Iterable[int], wait: float = 2.0) -> list[subprocess.Popen[bytes]]:
    """A burner (burn.c) on each of cpus, each in a cgroup of its own beside the nodes' (cgroup.burner_settings). launch
    -c moves itself there before it execs burn, so no burner ever runs elsewhere. Returns their processes once every one
    is in its cgroup and running (RuntimeError otherwise)."""
    procs, dirs, entries = {}, {}, Entries()
    for c in cpus:
        d = dirs[c] = cgroup.make(*cgroup.burner_settings(c))
        argv = [str(LAUNCH), "-c", str(d), "--", str(BURN), str(c)]
        procs[c] = entries.start(functools.partial(run_apart, argv))
    end = time.monotonic() + wait
    waiting = set(procs)
    while waiting and time.monotonic() < end:
        waiting = {c for c in waiting if procs[c].poll() is None and procs[c].pid not in cgroup.procs(dirs[c])}
        time.sleep(0.01)
    time.sleep(0.05)  # one that could not set SCHED_IDLE or its CPU ends at once
    bad = sorted(waiting | {c for c, p in procs.items() if p.poll() is not None})
    if bad:
        raise RuntimeError(f"burners on CPUs {bad} did not start in their cgroups")
    return list(procs.values())
