"""The devices' numbers and the network's, asked of the C++ that has them (device/spec.h, device/network.h)."""
import subprocess
import sys

from common import BUILD


def device_lines(device, host_ghz=None, core=True):
    """A device's lines of a run's plan, and the network's, by their first word. host_ghz: the frequency that the run's
    host cores hold (None: the one that the core's costs were measured at). core False: its core is not charged.
    Raises ValueError, naming the devices, if none has that name."""
    said = device_info("--device", device, *(["--host-ghz", repr(host_ghz)] if host_ghz else []),
                       *([] if core else ["--no-core"]))
    return {line.split()[0]: line for line in said}


def parse_kinds(given, N):
    """The kinds of device that these --kind give a run of N nodes (device/kinds.h): [(name, its nodes, {what it has
    other than the nominal device: how much})]. Raises ValueError with what is wrong."""
    kinds = []
    for line in device_info("--kinds", str(N), *given) if given else []:
        name, nodes, *has = line.split()
        kinds.append((name, tuple(map(int, nodes.split(","))),
                      {what: float(x) for what, x in zip(has[::2], has[1::2], strict=True)}))
    return kinds


def device_info(*args):
    """The lines that device-info prints for these arguments. Raises ValueError with what it says is wrong."""
    exe = BUILD / "device-info"
    if not exe.exists():
        sys.exit(f"{exe} is missing: build it with cmake --build build (README.md)")
    r = subprocess.run([str(exe), *args], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(r.stderr.strip())
    return r.stdout.splitlines()
