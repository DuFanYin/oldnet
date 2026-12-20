"""The machines a node can stand for, and every number the runtime charges a node's time by: the run's plan takes them
from here (padding_lines(), through experiments.run), so a change of the device is a change of numbers here.

A device (DeviceSpec):
- its memory bandwidth, which resctrl caps (divided by the time dilation) or the padding charges;
- its core, as a host core's clock (ghz: graph ops, the rest): a node's CPU work takes the run's host clock over it
  times what it takes a host thread (docs/compute.md). The run's host clock is the one its cores are locked at
  (emulator/freq_lock.sh, host_clock()); unlocked, HOST_REF_GHZ;
- a core's cache (cache_kib): the padding keeps what a step's ops touched last, up to that many bytes, and an op reads
  the rest from the device's memory (device/memory.h, DeviceCache);
- its storage, the memory a node gets, and its kernel's socket limits (rmem_max, wmem_max). Its link is the network's
  (emulator/network.py), not its own.

The devices: duo256m, the compute node (one Cortex-A53 at 1 GHz with 256 MB in the package, a Milk-V Duo 256M's
class; given in absolute numbers: a host core at 0.25 GHz, 0.5 GB/s, a microSD card at 20 MB/s and
0.5 ms an access); pi5, a Raspberry Pi 5 (4 GB), to compare with; host, the host's own CPU, not padded.

A node's one core also does its kernel's network work and its protocol's, which the compute waits behind
(device/core.h; docs/compute.md): HOST_CORE_US is what the kernel's work on a datagram takes a host thread at
HOST_REF_GHZ, and the device takes HOST_REF_GHZ / ghz[1] times as long; the protocol's is charged by the instructions
it retires, each taking the device's core PROTOCOL_CPI cycles at ghz[1], and a message it takes in stands for
PROTOCOL_MESSAGE of them where its work is reckoned before it is done (core_costs(), the plan's core line). Both are
measured on the host: the kernel's on plain veth, the protocol's by the simulation at the target layout (simulate
--protocol-cost). device/spec.h's duo256m has the same, which tests/experiments/test_padding.py checks.

The socket limits are those of the OS image the spec assumes, 4 MiB for every device (host: the machine's own,
/proc/sys/net/core). A node's sockets count in its memory budget (runtime/node/budget.h), so the limit bounds what one
socket may ask, not what a node takes. A plan whose sockets ask more than its device's limits is refused before
anything starts (the plan's socket_max line).
"""
from dataclasses import dataclass
from pathlib import Path

SOCKET_MAX = 4194304    # bytes: net.core.rmem_max and wmem_max of the OS image the spec assumes
HOST_REF_GHZ = 5.4876   # GHz: the host's highest clock (cpuinfo_max_freq), a run's host clock when unlocked
# a node's kernel's network work, us of a host thread (the docstring): a datagram in, a datagram out
HOST_CORE_US = {"k_in": 1.09, "k_out": 0.48}
# the protocol's: the host's cycles an instruction of its code, and the instructions a message it takes in takes, on
# average (the docstring)
PROTOCOL_CPI = 0.8
PROTOCOL_MESSAGE = 10100


@dataclass(frozen=True)
class DeviceSpec:
    mem_bw: float           # GB/s: what decoding reads weights at (the memory, or the CPU where it is slower)
    ghz: tuple | None       # its core as a host core's clock, GHz: (graph ops, the rest); None: not emulated
    memory_mib: int = 4096  # what a node may use on it (memory.max): the device's less its system's
    dilation: float = 4     # time dilation for nodes of it
    graph_cap: float | None = None  # MiB a node keeps of its steps' graphs (model/run/runner.h); None: no cap
    cache_kib: int = 512    # a core's cache, the padding's (device/memory.h, DeviceCache)
    storage_mbs: float = 0  # its storage's rate, MB/s (0: not emulated)
    storage_ms: float = 0   # its storage's latency: a read or write waits this long besides its bytes
    rmem_max: int | None = SOCKET_MAX   # its kernel's net.core.rmem_max, bytes; None: the machine's own
    wmem_max: int | None = SOCKET_MAX   # its kernel's net.core.wmem_max, bytes; None: the machine's own


    @property
    def cpu(self):
        """times slower than a host thread at HOST_REF_GHZ: (graph ops, the rest); None: not emulated"""
        return tuple(HOST_REF_GHZ / g for g in self.ghz) if self.ghz else None


def at_ref(*ratios):
    """a core given as times slower than a host thread at HOST_REF_GHZ, as its clock"""
    return tuple(HOST_REF_GHZ / r for r in ratios)


DEVICES = {
    "duo256m": DeviceSpec(0.5, (0.25, 0.25), 200, dilation=1, graph_cap=16, cache_kib=2048, storage_mbs=20,
                      storage_ms=0.5),
    "pi5": DeviceSpec(10, at_ref(2.1, 4.35)),
    "host": DeviceSpec(10, None, rmem_max=None, wmem_max=None),
}


def socket_max(device):
    """the device's socket limits, bytes (net.core.rmem_max, wmem_max): its OS image's, or with device None or
    host, the machine's own"""
    d = DEVICES[device] if device else None
    if d and d.rmem_max and d.wmem_max:
        return d.rmem_max, d.wmem_max
    return tuple(int(Path(f"/proc/sys/net/core/{k}").read_text()) for k in ("rmem_max", "wmem_max"))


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
    """The numbers of the plan's core line for a node of device ("core <in> <out> <instruction_ps>
    <message_instructions>", device/core.h's CoreCosts): the wall ns its one core takes for the kernel's work on a
    datagram taken in and on one sent, HOST_CORE_US times HOST_REF_GHZ / ghz[1] (the device's single-threaded work;
    HOST_CORE_US is as at HOST_REF_GHZ whatever the run's host clock) times the dilation; the wall ps an instruction of
    the protocol's takes it, PROTOCOL_CPI cycles at ghz[1] times the dilation; and PROTOCOL_MESSAGE. None if its CPU is
    not emulated."""
    ghz = DEVICES[device].ghz
    if not ghz:
        return None
    h, f = HOST_CORE_US, HOST_REF_GHZ / ghz[1] * dilation * 1e3
    return h["k_in"] * f, h["k_out"] * f, PROTOCOL_CPI / ghz[1] * dilation * 1e3, PROTOCOL_MESSAGE


def padding_lines(device, dilation, core=True, host_ghz=HOST_REF_GHZ):
    """The plan's lines for a node of device's CPU and memory (runtime/run_plan.h): pad, with the device's cache, and
    its core's (core false: its protocol and kernel run free); none if its CPU is not emulated.
    host_ghz: the clock the run's host cores hold (host_clock())"""
    pad = cpu_padding(device, dilation, host_ghz)
    if not pad:
        return []
    lines = ["pad " + " ".join(f"{x:g}" for x in pad), f"cache_kib {DEVICES[device].cache_kib}"]
    if core:
        lines.append("core " + " ".join(f"{x:.0f}" for x in core_costs(device, dilation)))
    return lines
