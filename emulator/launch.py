"""Running programs inside nodes: the command line of launch (launch.c) and exit codes; burn (burn.c). Both
are built by CMake (emulator/CMakeLists.txt) into build/."""
from pathlib import Path

from emulator import BUILD, built, cgroup, rdt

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
