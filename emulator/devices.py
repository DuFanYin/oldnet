"""The machines a node can stand for: their memory bandwidth, which resctrl caps (divided by the time
dilation) or the padding charges, how much slower than one of the host's threads their CPU is, which the
runtime pads its CPU work to (docs/compute.md), a core's cache, their storage, their network port and the
memory a node gets on them. From public numbers, as none of them is at hand. Every number the runtime
charges a node's time by comes from here, through the run's plan (padding_lines(), experiments.run): a
change of the device is a change of numbers here.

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
  caps in steps of 1/8 GB/s, and 0.4 / 4 would be 0.125, a quarter too fast. Its storage, a microSD card:
  20 MB/s, and 0.5 ms a read or write besides its bytes (a card of the SD Association's application
  performance class A1 does at least 1500 random reads of 4 KiB a second, 0.67 ms each, of which 0.2 ms is
  the 4 KiB at 20 MB/s).
- pi5, a Raspberry Pi 5 (4 GB): Geekbench 6 multi-core 1600 and single-core 770 against the host's
  single-core 3350, so 2.1 for graph ops on its 4 cores and 4.35 for single-threaded work; reads at
  10 GB/s (Arm measured 11.8-13.8); Gigabit Ethernet.
- laptop: 20 GB/s, an order of magnitude; its CPU is not emulated (a head node, emulator/topo.py).
- host: a Pi 5's bandwidth with the host's CPU, not padded (the runs before 12-08).

A core's cache is one number, cache_kib: the padding takes an op on more data to read it from the device's
memory, and resctrl gives a node of the spun padding the whole ways of L3 (2 MiB each) that hold it, one at
least, so more than the device's when it is less than a way. It is 512 KiB for every device, the value every
measurement so far used: the devices' own caches are not known here (a Pi 5 has 2 MB of L3 and 512 KB of L2 a
core; the Duo 256M's Cortex-A53 is not documented); the device's own is a change of this number only.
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
    cache_kib: int = 512    # a core's cache: the padding's; the spun padding's L3 the ways holding it (one)
    storage_mbs: float = 0  # its storage's rate, MB/s (0: not emulated)
    storage_ms: float = 0   # its storage's latency: a read or write waits this long besides its bytes


DEVICES = {
    "pi4": Device(4, (4.62, 10.44), "1gbit", 900),
    "zero2w": Device(1.5, (9.3, 22.4), "100mbit", 350),
    "duo256m": Device(0.4, (22.4, 22.4), "100mbit", 200, dilation=1, graph_cap=16, storage_mbs=20, storage_ms=0.5),
    "pi5": Device(10, (2.1, 4.35)),
    "laptop": Device(20, None),
    "host": Device(10, None),
}


def cpu_padding(device, dilation, cpu=None):
    """The numbers of the runtime's plan file's pad line for a node of device ("pad <ops> <sw> <GB/s>"): wall
    time to add per ns of CPU so that CPU work takes cpu (default the device's) times a host thread's
    time in emulated time (wall / dilation), cpu * dilation - 1, for graph ops and the rest; and the
    bandwidth in wall-clock GB/s, for ops on data beyond a core's cache. None if the CPU is not
    emulated."""
    d = DEVICES[device]
    cpu = cpu or d.cpu
    if not cpu:
        return None
    return (*(max(0.0, r * dilation - 1) for r in cpu), d.mem_bw / dilation)


def padding_lines(device, dilation, slept):
    """The plan's lines for a node of device's CPU and memory (runtime/plan.h): pad, slept or spun, with the
    device's cache; none if its CPU is not emulated"""
    pad = cpu_padding(device, dilation)
    if not pad:
        return []
    return ["pad " + " ".join(f"{x:g}" for x in pad) + (" sleep" if slept else ""),
            f"cache_kib {DEVICES[device].cache_kib}"]
