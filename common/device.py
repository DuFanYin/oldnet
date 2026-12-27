"""The devices' numbers and the network's, as the C++ has them (device/spec.h, device/network.h): the one source of what
a node is charged by and of its link."""
import subprocess
import sys

from common import BUILD


def device_lines(device, host_ghz=None, core=True):
    """A device's lines of a run's plan and the network's, by first word: model-info --device. host_ghz: the clock the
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
