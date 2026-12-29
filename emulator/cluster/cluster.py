"""The emulated cluster as a value: all that a bring-up makes (build.py works it out, emulator/kernel/ makes it). A
state file keeps it as its fields (dataclasses.asdict), and of() reads it back."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LinkEnd:
    """One end of a node's link: the namespace it is in, its device there, its address and MAC"""

    ns: str
    dev: str
    ip: str
    mac: str


@dataclass(frozen=True)
class NodeLink:
    """A node's link: a veth pair to the router"""

    node: LinkEnd
    router: LinkEnd


@dataclass(frozen=True)
class LinkSpec:
    """What a node's link is, in the units a config gives: its rates up and down, the one-way delay to any node, the
    jitter's mean (from 0 to twice it), the packets lost, and the mean run they are lost in (Gilbert's model when over
    1)"""

    up: str
    down: str
    delay: str
    jitter: str
    loss: str
    burst: float


@dataclass(frozen=True)
class Uplink:
    """What netem is given at the node's end: the rate; its delay and the spread about it; the loss"""

    rate: str
    delay: str
    jitter: str
    loss: str
    burst: float


@dataclass(frozen=True)
class Downlink:
    """What netem is given at the router's end: the rate"""

    rate: str


@dataclass(frozen=True)
class Shaping:
    """A link as tc shapes it: the LinkSpec dilated (network.dilate)"""

    up: Uplink
    down: Downlink


@dataclass(frozen=True)
class Profile:
    """What a node gets of the host: its share of a CPU (None: the config gives each node its CPUs), its memory in
    bytes, the memory bandwidth resctrl caps it at, GB/s (None: no cap can be made)"""

    name: str
    cpu: float | None
    memory: int
    mem_bw: float | None


@dataclass(frozen=True)
class Node:
    """A node: `ns` names its network namespace and its cgroup; `cpus` is where it may run, `share` how much of them it
    has; `storage` is where its storage is mounted; `rdt` is its resctrl group"""

    id: int
    ns: str
    cpus: str
    share: float
    memory: int
    profile: str
    ip: str
    gateway: str
    storage: str | None = None
    rdt: str | None = None


@dataclass(frozen=True)
class RdtShare:
    """What a resctrl group gets on a CCD: its bandwidth as resctrl counts it (eighths of a GB/s) and in GB/s, and its
    L3 ways, a mask in hex"""

    mb: int
    l3: str
    gbs: float


@dataclass(frozen=True)
class RdtGroup:
    """A resctrl group, and what it gets on each CCD that it is on"""

    name: str
    ccds: dict[int, RdtShare]


@dataclass(frozen=True)
class CpuSettings:
    """How the nodes share the experiment's CPUs. slice_us 0: the kernel's own; period_us 0: no quota"""

    mode: str
    placement: str
    cpus: str
    slice_us: int
    period_us: int


@dataclass(frozen=True)
class StorageSpec:
    """The nodes' storages: the directory they are mounted under, and the size of one in bytes"""

    dir: str
    each: int


@dataclass(frozen=True)
class Cluster:
    """`rdt` is empty with no cap on the memory bandwidth; `burn` is the CPUs that have a burner"""

    name: str
    links: tuple[NodeLink, ...]
    link: LinkSpec
    shaping: Shaping
    profiles: tuple[Profile, ...]
    dilation: float
    rdt: tuple[RdtGroup, ...]
    burn: tuple[int, ...]
    cpu: CpuSettings
    nodes: tuple[Node, ...]
    storage: StorageSpec | None

    def nodes_by_profile(self) -> list[tuple[Profile, list[int]]]:
        """[(a profile, the ids of the nodes of it)]"""
        return [(p, [n.id for n in self.nodes if n.profile == p.name]) for p in self.profiles]


def of(said: dict[str, Any]) -> Cluster:
    """The cluster whose fields these are (dataclasses.asdict, through JSON)"""
    shaping, storage = said["shaping"], said["storage"]
    return Cluster(
        **{
            **said,
            "links": tuple(NodeLink(LinkEnd(**x["node"]), LinkEnd(**x["router"])) for x in said["links"]),
            "link": LinkSpec(**said["link"]),
            "shaping": Shaping(Uplink(**shaping["up"]), Downlink(**shaping["down"])),
            "profiles": tuple(Profile(**p) for p in said["profiles"]),
            "rdt": tuple(
                RdtGroup(g["name"], {int(ccd): RdtShare(**share) for ccd, share in g["ccds"].items()})
                for g in said["rdt"]
            ),
            "burn": tuple(said["burn"]),
            "cpu": CpuSettings(**said["cpu"]),
            "nodes": tuple(Node(**n) for n in said["nodes"]),
            "storage": StorageSpec(**storage) if storage else None,
        }
    )
