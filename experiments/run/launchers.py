"""Where a run's processes run: on this host (LocalLauncher), or each in a node of the emulator (EmulatedLauncher),
which launcher_of() brings up for them and down again."""

import fcntl
import json
import math
import socket
import struct
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from common.record import ExperimentRecord
from emulator import lifecycle
from emulator.cluster.cluster import Node
from emulator.cluster.config import Config, Emulation, Nodes, nodes_config
from emulator.cluster.placement import order
from emulator.host.facts import ccd_and_core_of
from emulator.kernel import cgroup, launch, netns
from emulator.measure.link_delay import need_latency_probe
from experiments.run.calibration import calibrate
from experiments.run.device import cpu_lines, describe_message_work, device_of, message_instructions
from experiments.run.faults import Cut
from experiments.run.host import NodeCpus, child_setup
from experiments.run.logs import LogWriter
from experiments.run.options import Options, refusal
from experiments.run.placement import place
from experiments.run.plan_file import node_memory


def host_ip(ifname: str = "eth0") -> str:
    """this host's address on ifname: a network's MTU (the loopback's is 64 KiB: no datagram would go in fragments)"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname.encode()))[20:24])


class LocalLauncher:
    """this host: every process at its address, one port each"""

    def __init__(self) -> None:
        self.host = host_ip()
        self.pad: list[str] = []
        self.device: dict[str, str] = {}

    def ip(self, i: int) -> str:
        return self.host

    def popen(self, logs: LogWriter, i: int, cmd: Sequence[object], path: Path, mode: str) -> subprocess.Popen[bytes]:
        return logs.popen([str(c) for c in cmd], path, mode, preexec_fn=child_setup)

    def cgroup(self, i: int) -> Path | None:
        return None

    def storage_each(self) -> int:
        # The storage is a directory of the host's: its pages are in no node's cgroup.
        return 0

    def cut(self, no: int, cut: Cut, begins: bool) -> None:
        raise ValueError("no path is cut on the host")  # (the options refuse it)


class EmulatedLauncher:
    """The emulator: process i (the requesters after the nodes) in the namespace and cgroup of the emulator's node i.
    device: the nominal device's lines at the frequency its costs were measured at; pad: its CPU's of them, and the
    costs. probes: the emulator's nodes that are the readings' probe ends"""

    def __init__(self, emu: lifecycle.Emulation, device: dict[str, str], pad: list[str], probes: Sequence[int]) -> None:
        self.cluster, self.device, self.pad, self.probes = emu.cluster, device, pad, probes
        self.entries = launch.Entries()

    def at(self, i: int) -> Node:
        return self.cluster.nodes[i]

    def ip(self, i: int) -> str:
        return self.at(i).ip

    def popen(self, logs: LogWriter, i: int, cmd: Sequence[object], path: Path, mode: str) -> subprocess.Popen[bytes]:
        return self.entries.start(
            lambda: logs.popen(launch.argv(self.cluster, self.at(i), cmd), path, mode, preexec_fn=child_setup)
        )

    def cgroup(self, i: int) -> Path | None:
        return cgroup.NODES / self.at(i).ns

    def storage_each(self) -> int:
        """the bytes a node's storage holds at the most: its pages are its cgroup's (emulator/kernel/storage.py)"""
        return self.cluster.storage.each if self.cluster.storage else 0

    def cut(self, no: int, cut: Cut, begins: bool) -> None:
        """cut number no (an endpoint is the emulator's node of its number) begins, or ends"""
        (netns.cut if begins else netns.heal)(self.cluster, no, cut.a, cut.b, cut.oneway)


Launcher = LocalLauncher | EmulatedLauncher


@dataclass(frozen=True)
class HostShare:
    """What an emulated run takes of this host: its nodes' CPUs; the memory of a node of the nominal device and each
    node's storage, MiB, which are limits; and what all its processes hold at the most by their budget, bytes"""

    cpus: NodeCpus
    memory: float
    storage: float
    holds: int


@dataclass(frozen=True)
class EmulatedPlaces:
    """The emulator's config for a run; the most nodes of one stage on a thread; the emulator's nodes that are the
    probe ends"""

    config: Config
    max_per_thread: int
    probes: list[int]


def network_of(o: Options) -> dict[str, object]:
    """the run's network as the emulator's config gives it (emulator/cluster/network.py)"""
    link = o.link
    return {
        "up": f"{link.up_mbit:g}mbit",
        "down": f"{link.down_mbit:g}mbit",
        "delay": f"{link.delay_ms:g}ms",
        "jitter": f"{link.jitter_ms:g}ms",
        "loss": link.loss,
        "burst": link.burst,
    }


def emulated_places(o: Options, share: HostShare, core_of: dict[int, tuple[int, int]], d: Path) -> EmulatedPlaces:
    """The emulator's config for a run: an emulator node for each of its processes (the nodes, then the requesters), on
    the thread place() gives it; then one more on each thread that has nodes, a probe end of the run's network readings
    (experiments/run/readings.py). A requester and a probe end have the memory of a node of the nominal device. No
    resctrl group: the padding charges the device's memory. A node's storage is mounted at <the plan's dir>/n<i>
    (DiskStorage). core_of: the share's CPUs' {cpu: (ccd, core)}."""
    thread, max_per_thread = place(order(share.cpus.cpus(), core_of, "spread"), o.N, o.S, o.P, len(o.prompts))
    ends = list(dict.fromkeys(thread[: o.N]))
    count = len(thread) + len(ends)
    named = {i: k.name for k in o.kinds for i in k.nodes}
    memory = {"nominal": share.memory, **{k.name: node_memory(o, share.memory, k.nodes[0]) for k in o.kinds}}
    profiles = {name: {"memory": f"{math.ceil(mib)}M"} for name, mib in memory.items()}
    config = nodes_config(
        f"run{o.N}",
        Nodes(
            count,
            [named.get(i, "nominal") for i in range(count)] if named else profiles["nominal"],
            share.cpus.text,
            cpus_each=map(str, [*thread, *ends]),
            profiles=profiles if named else None,
        ),
        emulation=Emulation(o.dilation, burn=True),
        network=network_of(o),
        storage={"dir": str(d), "each": f"{math.ceil(share.storage * 1024)}K"},
    )
    return EmulatedPlaces(config, max_per_thread, list(range(len(thread), count)))


@contextmanager
def launcher_of(
    o: Options, d: Path, rec: ExperimentRecord, plan: Sequence[str], share: HostShare | None
) -> Iterator[Launcher]:
    """LocalLauncher() (share None), or the emulator brought up for the run's nodes and requesters (always brought down;
    the placement's lines and the emulator's go to rec); plan: the plan's lines but the places (calibrate())"""
    if share is None:
        yield LocalLauncher()
        return
    places = emulated_places(o, share, ccd_and_core_of(share.cpus.cpus()), d)
    try:  # laid out before the calibration, which takes a while
        lifecycle.cluster_of(places.config, f"the emulator: {places.config['name']}")
    except lifecycle.RefusedError as e:
        raise refusal(str(e)) from e
    need_latency_probe()  # the readings'
    costs = calibrate(o.bin / "calibrate", share.cpus.cpus(), d, rec, plan)  # before the emulator's burners are up
    device = device_of(o.emulate, message_instructions(o.model, o.stages, o.P), core=o.core, host_ghz=costs.ghz)
    with lifecycle.emulated(rec, places.config, log=lambda s: rec.log(f"  emulator: {s}"), holds=share.holds) as emu:
        threads = len(set(places.config["nodes"]["cpus_each"]))
        rec.log(
            f"  placement: a stage's nodes spread over the threads, at most {places.max_per_thread} on one; a "
            f"burner on each of {threads} threads"
        )
        if cpu_lines(device):
            rec.log(
                f"  device: {o.emulate} (device/spec.h), its time reckoned at the clock its costs were measured "
                f"at, {costs.ghz:.2f} GHz; {describe_message_work(o.device)}"
            )
        for kind in o.kinds:
            rec.log(f"  another kind of device than {o.emulate}: {kind}")
        (d / "network.json").write_text(
            json.dumps(
                {
                    "link": asdict(emu.cluster.link),
                    "nodes": [{"id": x.id, "ns": x.ns, "ip": x.ip, "cpus": x.cpus} for x in emu.cluster.nodes],
                },
                indent=1,
            )
        )
        yield EmulatedLauncher(emu, device, [*cpu_lines(device), *costs.lines], places.probes)
