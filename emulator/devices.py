"""The machines a node can stand for: their memory bandwidth, which resctrl caps (divided by the time
dilation), how much slower than one of the host's threads their CPU is, which the runtime pads its
CPU work to (the design notes), their network port and the memory a node gets on them.
From public numbers, as none of them is at hand (the design notes).

The three devices of the study, from the strongest down (12-08), and the Pi 5 they are compared to:
- pi4, a Raspberry Pi 4 (1 GB): 4 x Cortex-A72 at 1.8 GHz, LPDDR4. 2.2 and 2.4 times slower than a Pi 5
  (the Raspberry Pi blog); 4 GB/s (STREAM 3.4-3.8, RAMspeed 4.2-4.4; a 1.2 GB model decodes 2.5
  times slower than on a Pi 5, Llama 3.2 3B about 3 times); Gigabit Ethernet.
- zero2w, a Raspberry Pi Zero 2 W: 4 x Cortex-A53 at 1 GHz, 512 MB LPDDR2 (425 MiB seen). sbc-bench's
  7-zip 2.0 (all cores) and 2.15 (one) times slower than a Pi 4, memcpy half; decoding about 1.5 GB/s
  (a Pi 3 B+, the same memory with a 1.4 GHz CPU, decodes TinyLlama at about 1.9); no Ethernet port:
  a USB 2.0 adapter, 100 Mbit (94 Mbit/s measured on the CM0, the same chip).
- duo256m, a Milk-V Duo 256M booted on its Arm core: 1 x Cortex-A53 at 1 GHz, 256 MB in the package.
  One core of the Zero 2 W's kind and clock; decoding bound by that core, about 0.4 GB/s (its memory
  copies at 1.4 GB/s, sbc-bench on the Duo S); 100 Mbit Ethernet. Its cap needs dilation 1: resctrl
  caps in steps of 1/8 GB/s, and 0.4 / 4 would be 0.125, a quarter too fast.
- pi5, a Raspberry Pi 5 (4 GB): Geekbench 6 multi-core 1600 and single-core 770 against the host's
  single-core 3350, so 2.1 for graph ops on its 4 cores and 4.35 for single-threaded work; reads at
  10 GB/s (Arm measured 11.8-13.8); Gigabit Ethernet.
- laptop: 20 GB/s, an order of magnitude; its CPU is not emulated (a head node, emulator/topo.py).
- host: a Pi 5's bandwidth with the host's CPU, not padded (the runs before 12-08).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Device:
    mem_bw: float           # GB/s: what decoding reads weights at (the memory, or the CPU where it is slower)
    cpu: tuple | None       # times slower than a host thread: (graph ops, the rest); None: not emulated
    link: str = "1gbit"     # its network port
    memory_mib: int = 4096  # what a node may use on it (memory.max): the device's less its system's
    dilation: float = 4     # time dilation for nodes of it
    graph_cap: float | None = None  # MiB a node keeps of its steps' graphs (model/runner.h); None: no cap


DEVICES = {
    "pi4": Device(4, (4.62, 10.44), "1gbit", 900),
    "zero2w": Device(1.5, (9.3, 22.4), "100mbit", 350),
    "duo256m": Device(0.4, (22.4, 22.4), "100mbit", 200, dilation=1, graph_cap=16),
    "pi5": Device(10, (2.1, 4.35)),
    "laptop": Device(20, None),
    "host": Device(10, None),
}


def cpu_padding(device, dilation, cpu=None):
    """What the runtime's plan file takes for a node of device ("pad <ops> <sw> <GB/s>"): wall time
    to add per ns of CPU so that CPU work takes cpu (default the device's) times a host thread's
    time in emulated time (wall / dilation), cpu * dilation - 1, for graph ops and the rest; and the
    bandwidth in wall-clock GB/s, for ops on data beyond a core's cache. None if the CPU is not
    emulated."""
    d = DEVICES[device]
    cpu = cpu or d.cpu
    if not cpu:
        return None
    return (*(max(0.0, r * dilation - 1) for r in cpu), d.mem_bw / dilation)
