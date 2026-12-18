"""The machines a node can stand for: their memory bandwidth, which resctrl caps (divided by the time
dilation) or the padding charges, their core's clock as a host core's (a Zen 5 core of the host at that many
GHz), which the runtime pads its CPU work to (docs/compute.md), a core's cache, their storage, their network
port and the memory a node gets on them. From public numbers, as none of them is at hand. Every number the runtime
charges a node's time by comes from here, through the run's plan (padding_lines(), experiments.run): a
change of the device is a change of numbers here. Its one core's network work too (HOST_CORE_US, below).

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
  copies at 1.4 GB/s, sbc-bench on the Duo S); 100 Mbit Ethernet. The compute node of the study is given
  in absolute numbers (item 44, the owner 12-12, 12-17): a host core at 0.25 GHz (the estimate above, 22.4
  times slower than a host thread at its 5.49 GHz, is 0.245) and 0.5 GB/s, a whole number of resctrl's
  steps of 1/8 GB/s at dilation 1, 2 and 4; its performance is close to the Duo 256M's. Its storage, a microSD card:
  20 MB/s, and 0.5 ms a read or write besides its bytes (a card of the SD Association's application
  performance class A1 does at least 1500 random reads of 4 KiB a second, 0.67 ms each, of which 0.2 ms is
  the 4 KiB at 20 MB/s).
- pi5, a Raspberry Pi 5 (4 GB): Geekbench 6 multi-core 1600 and single-core 770 against the host's
  single-core 3350, so 2.1 for graph ops on its 4 cores and 4.35 for single-threaded work; reads at
  10 GB/s (Arm measured 11.8-13.8); Gigabit Ethernet.
- laptop: 20 GB/s, an order of magnitude; its CPU is not emulated (a head node, emulator/topo.py).
- host: a Pi 5's bandwidth with the host's CPU, not padded (the runs before 12-08).

A core's cache is one number, cache_kib: the padding keeps what a step's ops touched last, up to that many
bytes, and an op reads the rest of what it reads and writes from the device's memory (device/pad.h, DeviceCache).
The compute node's is 2 MiB (item 44, the owner 12-17), the L3 the emulator's resctrl gives a node that runs (one way
of its CCD's 16), so the padding and the host's cache agree; the other devices keep the 512 KiB every measurement
before 12-17 used (a Pi 5 has 2 MB of L3 and 512 KB of L2 a core).

A core's clock is a host core's at that many GHz (ghz: graph ops, the rest). A node's CPU work takes the host's clock
over it times what it takes a host thread: the run's host clock, the one its cores are locked at (emulator/freq_lock.sh;
host_clock()), so the charge is the same however the host runs. Unlocked, a run takes the host's highest clock,
HOST_REF_GHZ, the reference every ratio before item 44 was estimated against, and its device time is then a
relative one: the cores hold less than that when busy (5.03 GHz with the experiment's 16 threads busy, 12-17).

A node's one core also does its protocol's and its kernel's network work, which the compute waits behind (device/core.h;
docs/compute.md): HOST_CORE_US, what that work takes a host thread, measured on the runtime of 12-16 (item 122,
unlocked; taken as at HOST_REF_GHZ, so its device cost does not move with the run's host clock,
runs/tmp/t122m): the protocol's main thread 1.33-1.42 us of user CPU a datagram either way over a run of long0:128,
split by its profile's phases into p_in 1.6 a message it takes in and p_out 0.7 a datagram it sends, and 0.3 ms a
second of its life (per_s: its ticks and timers); the kernel, on plain veth between two namespaces, 0.54 us receiving
a datagram and 0.55 reading it (k_in), 0.48 sending one (k_out). The device takes HOST_REF_GHZ / ghz[1] times as long,
single-threaded work, the kernel's taken alike (ghz[1] is the compute's: that this code is as fast is assumed): on the
duo256m 59.0 us a message in, 25.9 us a datagram out, 6.6 ms a second. A node of long0:128 took 1727 datagrams a
second and sent 880: 134 ms a second of such work against 116 of compute, as the runtime measured (1.11-1.15), at
the 0.245 GHz before item 44. The
plan's core line (core_costs()); the simulator's WorldConfig has the duo256m's (tests/experiments/test_padding.py
checks them against these). A run with the core not charged (experiments.run --no-core) is measured as p_in, p_out
and per_s were: its report sets the loops' user CPU against them (experiments.run.report, core_lines).

A socket's buffers are bounded by the device's kernel, not its hardware: net.core.rmem_max and wmem_max, the
most a process may ask for a socket's receive and send buffer (the kernel counts twice what is asked). They are
the settings of the OS image the spec assumes, rmem_max and wmem_max here, in bytes. A stock Linux kernel's
default is 212992 (208 KiB), far less than a node's UDP socket asks: at chunk 8, 400 KB to receive a chunk's
hidden states, and 1.1 MB for a stage's partial sums by multicast with 16 nodes a layer (runtime/net.cpp,
udp_bufs). The image this spec assumes, for every device, sets both to 4194304 (4 MiB) in its sysctl.d, the
value of the container and the host (12-13). For the duo256m that is what costs nothing to allow: a socket's
buffers count in the node's 200 MiB as its budget charges them (layout/node_budget.h, network), so the limit bounds
what one socket may ask, not what a node takes; 4 MiB holds every socket of the study's layouts at chunk 8 (the
most one asks is 1.1 MB) with room for longer chunks; and a run on the host as a user without CAP_NET_ADMIN meets
the same limit as the device. host: the machine's own (/proc/sys/net/core), read when the plan is made. A plan
whose sockets ask more than its device's limits is refused before anything starts (the plan's socket_max line);
a node with CAP_NET_ADMIN forces its buffers to what its budget asks, so never beyond the device's limits, and
one without it gets the host's limit and does not start if that is less (the host does not meet the spec).
"""
from dataclasses import dataclass
from pathlib import Path

SOCKET_MAX = 4194304    # bytes: net.core.rmem_max and wmem_max of the OS image the spec assumes
HOST_REF_GHZ = 5.4876   # GHz: the host's highest clock (cpuinfo_max_freq), what every ratio before item 44 was against
# a node's protocol's and kernel's network work, us of a host thread (the docstring): a message in, a datagram out, a
# second of its life
HOST_CORE_US = {"p_in": 1.6, "p_out": 0.7, "per_s": 300, "k_in": 1.09, "k_out": 0.48}


@dataclass(frozen=True)
class Device:
    mem_bw: float           # GB/s: what decoding reads weights at (the memory, or the CPU where it is slower)
    ghz: tuple | None       # its core as a host core's clock, GHz: (graph ops, the rest); None: not emulated
    link: str = "1gbit"     # its network port
    memory_mib: int = 4096  # what a node may use on it (memory.max): the device's less its system's
    dilation: float = 4     # time dilation for nodes of it
    graph_cap: float | None = None  # MiB a node keeps of its steps' graphs (model/run/runner.h); None: no cap
    cache_kib: int = 512    # a core's cache, the padding's (device/pad.h, DeviceCache)
    storage_mbs: float = 0  # its storage's rate, MB/s (0: not emulated)
    storage_ms: float = 0   # its storage's latency: a read or write waits this long besides its bytes
    rmem_max: int | None = SOCKET_MAX   # its kernel's net.core.rmem_max, bytes; None: the machine's own
    wmem_max: int | None = SOCKET_MAX   # its kernel's net.core.wmem_max, bytes; None: the machine's own


    @property
    def cpu(self):
        """times slower than a host thread at HOST_REF_GHZ: (graph ops, the rest); None: not emulated"""
        return tuple(HOST_REF_GHZ / g for g in self.ghz) if self.ghz else None


def at_ref(*ratios):
    """a core given as times slower than a host thread at HOST_REF_GHZ, as its clock (the devices estimated so)"""
    return tuple(HOST_REF_GHZ / r for r in ratios)


DEVICES = {
    "pi4": Device(4, at_ref(4.62, 10.44), "1gbit", 900),
    "zero2w": Device(1.5, at_ref(9.3, 22.4), "100mbit", 350),
    "duo256m": Device(0.5, (0.25, 0.25), "100mbit", 200, dilation=1, graph_cap=16, cache_kib=2048, storage_mbs=20,
                      storage_ms=0.5),
    "pi5": Device(10, at_ref(2.1, 4.35)),
    "laptop": Device(20, None),
    "host": Device(10, None, rmem_max=None, wmem_max=None),
}


def socket_max(device):
    """the device's socket limits, bytes (net.core.rmem_max, wmem_max): its OS image's, or with device None or
    host, the machine's own"""
    d = DEVICES[device] if device else None
    if d and d.rmem_max and d.wmem_max:
        return d.rmem_max, d.wmem_max
    return tuple(int(Path(f"/proc/sys/net/core/{k}").read_text()) for k in ("rmem_max", "wmem_max"))


def link_mbit(device):
    """a node's link, each way, Mbit/s (the plan's link_mbit line): the device's network port; with no device
    (on this host as it is: the loopback, no rate of its own) the protocol's 100"""
    if not device:
        return 100
    from emulator.topo import rate_bps
    return rate_bps(DEVICES[device].link) / 1e6


def host_clock(cpus=None, sys_dir="/sys"):
    """(GHz, locked): the clock the run's host cores hold: the one every CPU of cpus (default this process's) is
    locked at (scaling_min_freq = scaling_max_freq, emulator/freq_lock.sh), or, if any is not locked or they differ,
    HOST_REF_GHZ and False"""
    import os
    freqs = set()
    for c in sorted(cpus if cpus is not None else os.sched_getaffinity(0)):
        d = Path(sys_dir) / f"devices/system/cpu/cpu{c}/cpufreq"
        try:
            lo, hi = (int((d / f).read_text()) for f in ("scaling_min_freq", "scaling_max_freq"))
        except (OSError, ValueError):
            return HOST_REF_GHZ, False
        if lo != hi:
            return HOST_REF_GHZ, False
        freqs.add(hi)
    if len(freqs) != 1:
        return HOST_REF_GHZ, False
    return freqs.pop() / 1e6, True


def cpu_padding(device, dilation, host_ghz=HOST_REF_GHZ):
    """The numbers of the runtime's plan file's pad line for a node of device ("pad <ops> <sw> <GB/s>"): wall
    time to add per ns of CPU so that CPU work takes host_ghz / ghz times a host thread's time in emulated time
    (wall / dilation), ratio * dilation - 1, for graph ops and the rest; and the bandwidth in wall-clock GB/s,
    for the bytes an op reads and writes that are not in the cache. host_ghz is the clock the run's host cores
    hold (host_clock()). None if the CPU is not emulated."""
    d = DEVICES[device]
    if not d.ghz:
        return None
    return (*(max(0.0, host_ghz / g * dilation - 1) for g in d.ghz), d.mem_bw / dilation)


def core_costs(device, dilation):
    """The numbers of the plan's core line for a node of device ("core <in> <out> <per_s>"): wall ns its one core takes
    for a message the protocol takes in, a datagram it sends and a second of its life, HOST_CORE_US times
    HOST_REF_GHZ / ghz[1] (the device's single-threaded work; HOST_CORE_US is as at HOST_REF_GHZ whatever the run's
    host clock) times the dilation. None if its CPU is not emulated."""
    ghz = DEVICES[device].ghz
    if not ghz:
        return None
    h, f = HOST_CORE_US, HOST_REF_GHZ / ghz[1] * dilation * 1e3
    return (h["p_in"] + h["k_in"]) * f, (h["p_out"] + h["k_out"]) * f, h["per_s"] * f


def padding_lines(device, dilation, core=True, host_ghz=HOST_REF_GHZ):
    """The plan's lines for a node of device's CPU and memory (runtime/run_plan.h): pad, with the device's cache, and
    its core's (core false: its protocol and kernel run free, as before item 122); none if its CPU is not emulated.
    host_ghz: the clock the run's host cores hold (host_clock())"""
    pad = cpu_padding(device, dilation, host_ghz)
    if not pad:
        return []
    lines = ["pad " + " ".join(f"{x:g}" for x in pad), f"cache_kib {DEVICES[device].cache_kib}"]
    if core:
        lines.append("core " + " ".join(f"{x:.0f}" for x in core_costs(device, dilation)))
    return lines
