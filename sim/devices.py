"""The machines a node can stand for: their memory bandwidth, which resctrl caps (divided by the time
dilation), and how much slower than one of the host's threads their CPU is, which the engine pads
its CPU work to (the design notes). From public numbers, as none of them is at hand.

- pi5, a Raspberry Pi 5: Geekbench 6 multi-core 1600 and single-core 770 against the host's
  single-core 3350, so 2.1 for graph ops on its 4 cores and 4.35 for single-threaded work; reads at
  10 GB/s (Arm measured 11.8-13.8).
- pi4, a Raspberry Pi 4: 2.2 and 2.4 times slower than a Pi 5 (the Raspberry Pi blog); 4 GB/s
  (STREAM 3.4-3.8, RAMspeed 4.2-4.4; a 1.2 GB model decodes 2.5 times slower than on a Pi 5).
- laptop: 20 GB/s, an order of magnitude; its CPU is not emulated.
- host: a Pi 5's bandwidth with the host's CPU, not padded (the engine's runs before 12-08).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Device:
    mem_bw: float  # GB/s
    cpu: tuple | None  # times slower than a host thread: (graph ops, the rest); None: not emulated


DEVICES = {
    "pi5": Device(10, (2.1, 4.35)),
    "pi4": Device(4, (4.62, 10.44)),
    "laptop": Device(20, None),
    "host": Device(10, None),
}


def cpu_padding(device, dilation, cpu=None):
    """What the engine's plan file takes for a node of device ("pad <ops> <sw> <GB/s>"): wall time
    to add per ns of CPU so that CPU work takes cpu (default the device's) times a host thread's
    time in emulated time (wall / dilation), cpu * dilation - 1, for graph ops and the rest; and the
    bandwidth in wall-clock GB/s, for ops on data beyond a core's cache. None if the CPU is not
    emulated."""
    d = DEVICES[device]
    cpu = cpu or d.cpu
    if not cpu:
        return None
    return (*(max(0.0, r * dilation - 1) for r in cpu), d.mem_bw / dilation)
