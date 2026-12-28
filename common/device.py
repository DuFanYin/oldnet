"""The devices' numbers and the network's, as the C++ has them (device/spec.h, device/network.h): the one source of what
a node is charged by and of its link."""
import subprocess
import sys

from common import BUILD


def device_lines(device, host_ghz=None, core=True):
    """A device's lines of a run's plan and the network's, by first word: model-info --device. host_ghz: the clock the
    run's host cores hold (None: the one its core costs were measured at); core False: its core not charged.
    ValueError, naming the devices, if none has that name."""
    said = model_info("--device", device, *(["--host-ghz", repr(host_ghz)] if host_ghz else []),
                      *([] if core else ["--no-core"]))
    return {line.split()[0]: line for line in said}


def parse_kinds(given, N):
    """The kinds of device that these --kind give a run of N nodes, checked where the simulation's are (device/kinds.h):
    [(name, its nodes, {what it has other than the nominal device: how much})]. ValueError, with what is wrong."""
    kinds = []
    for line in model_info("--kinds", str(N), *given) if given else []:
        name, nodes, *has = line.split()
        kinds.append((name, tuple(map(int, nodes.split(","))),
                      {what: float(x) for what, x in zip(has[::2], has[1::2], strict=True)}))
    return kinds


def model_info(*args):
    """the lines model-info says of these; ValueError, with what it says is wrong"""
    exe = BUILD / "model-info"
    if not exe.exists():
        sys.exit(f"{exe} is missing: build it with cmake --build build (README.md)")
    r = subprocess.run([str(exe), *args], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(r.stderr.strip())
    return r.stdout.splitlines()
