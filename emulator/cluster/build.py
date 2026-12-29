"""build(): the cluster made of a config (config.py) on a host (emulator/host/facts.py), or what is wrong with the
config. Each section of a config is read by a function of its own, which refuses what is wrong there; then the nodes are
placed and put together.

The host's facts and the system's link come in as arguments, so a config can be checked without touching the system.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from common.ranges import fmt_list, parse_list
from emulator.cluster import network
from emulator.cluster.cluster import (
    Cluster,
    CpuSettings,
    LinkSpec,
    Node,
    Profile,
    RdtGroup,
    RdtShare,
    StorageSpec,
)
from emulator.cluster.config import DEFAULT_SLICE, PROFILES, Config
from emulator.cluster.names import node_name, rdt_group_name
from emulator.cluster.placement import PLACEMENTS, laid, place, share_of
from emulator.host.facts import HostFacts
from emulator.host.this_host import RDT_GROUPS, RDT_SUPPLY_GBS

SECTIONS = {"name", "nodes", "profiles", "network", "cpu", "emulation", "storage"}
PROFILE_KEYS = ("cpu", "memory", "mem_bw")
CPU_MODES = ("pin", "quota")
MAX_NODES = 4096
MAX_DILATION = 100
SIZE = re.compile(r"^(\d+)([KMG])$")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class NodesSection:
    """What a config says of its nodes. named: each node's profile, by name; of profiles, those that nodes have.
    cpus_each: the CPUs given each node, with which there are no shares and no placement to choose"""

    count: int
    named: list[str]
    profiles: dict[str, Profile]
    shares: list[Fraction]
    cpus_each: list[str] | None
    placement: str


@dataclass(frozen=True)
class EmulationSection:
    dilation: float
    rdt: bool
    burn: bool


def size_of(given: object, where: str) -> int:
    m = SIZE.match(str(given))
    if not m:
        raise ConfigError(f"{where}: {given!r}, expected e.g. 512M or 1G")
    return int(m[1]) << {"K": 10, "M": 20, "G": 30}[m[2]]


def read_profile(name: str, given: dict[str, Any], cpus_given: bool) -> tuple[Profile, Fraction]:
    """a profile, and the share of a CPU it gives (0 when the config gives each node its CPUs)"""
    unknown = set(given) - set(PROFILE_KEYS)
    if unknown:
        raise ConfigError(f"profiles.{name}: unknown keys {sorted(unknown)}, known: {', '.join(PROFILE_KEYS)}")
    try:
        share = Fraction(0) if cpus_given else share_of(given["cpu"])
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise ConfigError(f"profiles.{name}.cpu: {e}") from e
    return Profile(
        name,
        None if cpus_given else float(share),
        size_of(given.get("memory", "1G"), f"profiles.{name}.memory"),
        given.get("mem_bw"),
    ), share


def read_nodes(cfg: Config) -> NodesSection:
    said = cfg.get("nodes", {})
    count = said.get("count")
    if not isinstance(count, int) or not 1 <= count <= MAX_NODES:
        raise ConfigError(f"nodes.count: an integer from 1 to {MAX_NODES}")
    named = said.get("profile", "pi5")
    named = named if isinstance(named, list) else [named] * count
    if len(named) != count:
        raise ConfigError(f"nodes.profile: a profile's name, or a list of {count}, one a node")
    each = said.get("cpus_each")
    if each is not None and (not isinstance(each, list) or len(each) != count):
        raise ConfigError(f"nodes.cpus_each: a list of {count} CPU lists, one a node")
    known = {**PROFILES, **cfg.get("profiles", {})}
    profiles, share_by_profile = {}, {}
    for name in dict.fromkeys(named):
        if name not in known:
            raise ConfigError(f"nodes.profile: {name!r}, known: {', '.join(sorted(known))}")
        profiles[name], share_by_profile[name] = read_profile(name, known[name], each is not None)
    placement = said.get("placement", "ccd") if each is None else "given"
    if each is None and placement not in PLACEMENTS:
        raise ConfigError(f"nodes.placement: {placement!r}, one of {', '.join(PLACEMENTS)}")
    return NodesSection(count, named, profiles, [share_by_profile[name] for name in named], each, placement)


def read_cpus(cfg: Config, asked: NodesSection, host: HostFacts) -> tuple[list[int], str]:
    """the experiment's CPUs, inside the container's, and how the nodes share them (cpu.mode)"""
    said = cfg.get("nodes", {})
    cpus = parse_list(said["cpus"]) if "cpus" in said else list(host.cpus)
    outside = sorted(set(cpus) - set(host.cpus))
    if outside:
        raise ConfigError(
            f"nodes.cpus: {fmt_list(outside)} are outside the container's cpuset "
            f"{fmt_list(host.cpus)}; widen it with docker update --cpuset-cpus"
        )
    mode = cfg.get("cpu", {}).get("mode", "pin")
    if mode not in CPU_MODES:
        raise ConfigError(f"cpu.mode: {mode!r}, one of {', '.join(CPU_MODES)}")
    if asked.cpus_each is None:
        need = sum(asked.shares) if mode == "quota" else laid(asked.shares)[1]
        if need > len(cpus):
            raise ConfigError(
                f"{asked.count} nodes need {float(need):g} CPUs, but only {len(cpus)} are available ({fmt_list(cpus)})"
            )
    return cpus, mode


def read_storage(cfg: Config) -> StorageSpec | None:
    said = cfg.get("storage")
    if said is None:
        return None
    if not isinstance(said, dict) or set(said) != {"dir", "each"}:
        raise ConfigError("storage: dir, where the nodes' storages are mounted, and each, the size of one")
    if not isinstance(said["dir"], str) or not said["dir"].startswith("/"):
        raise ConfigError(f"storage.dir: {said['dir']!r}, expected an absolute path")
    return StorageSpec(said["dir"].rstrip("/"), size_of(said["each"], "storage.each"))


def check_memory(asked: NodesSection, storage: StorageSpec | None, host: HostFacts) -> None:
    """the nodes' memory, and their storages, whose pages are the nodes' too, within the container's"""
    need = sum(asked.profiles[name].memory for name in asked.named) + asked.count * (storage.each if storage else 0)
    if host.memory and need > host.memory:
        raise ConfigError(
            f"{asked.count} nodes need {need >> 20} MiB, more than the container's {host.memory >> 20} MiB"
        )


def read_slice(cfg: Config) -> int:
    """the scheduler's slice, us; 0: the kernel's own ("default")"""
    said = cfg.get("cpu", {}).get("slice", DEFAULT_SLICE)
    if said == "default":
        return 0
    if not network.TIME.match(said):
        raise ConfigError(f"cpu.slice: {said!r}, expected default or e.g. 0.3ms")
    slice_us = int(network.time_us(said))
    if not 100 <= slice_us <= 100000:
        raise ConfigError(f"cpu.slice: {said!r}, the kernel takes 0.1 ms to 100 ms")
    return slice_us


def read_cpu_settings(cfg: Config, asked: NodesSection, cpus: list[int], mode: str) -> CpuSettings:
    slice_us, period_us = read_slice(cfg), 0
    if asked.cpus_each is not None and mode != "pin":
        raise ConfigError("nodes.cpus_each needs cpu.mode pin")
    if mode == "quota":
        # cgroup v2: quota >= 1 ms, so the period must be at least 1 ms / the least share
        least = min(asked.shares)
        period_us = max(
            int(1000 / least) if least < 1 else 1000, int(network.time_us(cfg.get("cpu", {}).get("period", "10ms")))
        )
    return CpuSettings(mode, asked.placement, fmt_list(cpus), slice_us, period_us)


def read_link(cfg: Config, system: LinkSpec) -> LinkSpec:
    try:
        return network.link_of(cfg.get("network", {}), system)
    except ValueError as e:
        raise ConfigError(str(e)) from e


def read_emulation(cfg: Config, mode: str) -> EmulationSection:
    """The time dilation: links run so many times slower in wall-clock time, so that compute and communication keep the
    ratio they have on the machines the nodes stand for. Whether resctrl caps the nodes, and whether each of their CPUs
    has a burner"""
    said = cfg.get("emulation", {})
    unknown = set(said) - {"dilation", "rdt", "burn"}
    if unknown:
        raise ConfigError(f"emulation: unknown keys {sorted(unknown)}")
    dilation = said.get("dilation", 1)
    if not isinstance(dilation, (int, float)) or not 1 <= dilation <= MAX_DILATION:
        raise ConfigError(f"emulation.dilation: a number from 1 to {MAX_DILATION}")
    rdt, burn = said.get("rdt", False), said.get("burn", False)
    if rdt and mode != "pin":
        raise ConfigError("emulation.rdt needs cpu.mode pin (groups follow the CPUs nodes are pinned to)")
    if burn and mode != "pin":
        raise ConfigError("emulation.burn needs cpu.mode pin (a burner on each of the nodes' CPUs)")
    return EmulationSection(float(dilation), rdt, burn)


def place_given(cpus_each: list[str], cpus: list[int]) -> tuple[list[list[int]], list[Fraction]]:
    """the CPUs given each node, and its share of them with all the nodes running"""
    try:
        placed = [parse_list(str(x)) for x in cpus_each]
    except ValueError as e:
        raise ConfigError(f"nodes.cpus_each: {e}") from e
    outside = sorted({c for x in placed for c in x} - set(cpus))
    if outside or not all(placed):
        raise ConfigError(f"nodes.cpus_each: every node some of nodes.cpus {fmt_list(cpus)}, not {fmt_list(outside)}")
    count = Counter(map(tuple, placed))
    return placed, [Fraction(len(x), count[tuple(x)]) for x in placed]


def rdt_groups(
    placed: Sequence[Sequence[int]], profiles: Sequence[Profile], host: HostFacts, dilation: float
) -> tuple[tuple[RdtGroup, ...], list[str]]:
    """The resctrl groups that cap every node's memory bandwidth at its profile's mem_bw / dilation, and its L3 share (a
    way of 2 MB a group); and each node's group. placed and profiles: by node.

    Nodes pinned to the same CPUs never run at the same time, so one group per CPU set caps whichever of them runs, all
    alike. A group's limit is per CCD, so group k holds the k-th CPU set of every CCD."""
    nodes_on: dict[tuple[int, ...], list[int]] = {}
    for i, cpus in enumerate(placed):
        ccds = {host.places[c][0] for c in cpus}
        if len(ccds) > 1:
            raise ConfigError(f"emulation.rdt: node {i} spans CCDs {sorted(ccds)}")
        nodes_on.setdefault(tuple(cpus), []).append(i)
    by_ccd: dict[int, list[tuple[int, ...]]] = {}
    for cpus in nodes_on:
        by_ccd.setdefault(host.places[cpus[0]][0], []).append(cpus)
    slots = max(len(sets) for sets in by_ccd.values())
    if slots > RDT_GROUPS:
        raise ConfigError(
            f"emulation.rdt: {slots} CPU sets on one CCD, at most {RDT_GROUPS} "
            f"(16 classes of service, one is the root group's)"
        )
    groups = [RdtGroup(rdt_group_name(k), {}) for k in range(slots)]
    group_of = [""] * len(placed)
    for ccd, sets in sorted(by_ccd.items()):
        total = 0.0
        for k, cpus in enumerate(sorted(sets)):
            first, *others = [profiles[i] for i in nodes_on[cpus]]
            gbs = (first.mem_bw or 0) / dilation
            if gbs <= 0:
                raise ConfigError(f"emulation.rdt: profile {first.name!r} has no mem_bw")
            if any(p.mem_bw != first.mem_bw for p in others):
                raise ConfigError(f"emulation.rdt: nodes of unlike mem_bw on CPUs {fmt_list(cpus)}, which have one cap")
            total += gbs
            groups[k].ccds[ccd] = RdtShare(max(1, round(gbs * 8)), f"{1 << k:x}", round(gbs, 3))
            for i in nodes_on[cpus]:
                group_of[i] = groups[k].name
        if total > RDT_SUPPLY_GBS:
            raise ConfigError(
                f"emulation.rdt: CCD {ccd} groups may draw {total:.1f} GB/s at once, more than "
                f"{RDT_SUPPLY_GBS}; raise emulation.dilation"
            )
    return tuple(groups), group_of


def build(cfg: Config, host: HostFacts, system: LinkSpec) -> Cluster:
    """system: the link a node has unless the config gives its own (network.system_link())"""
    unknown = set(cfg) - SECTIONS
    if unknown:
        raise ConfigError(f"unknown sections {sorted(unknown)}")
    name = cfg.get("name")
    if not name or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", name):
        raise ConfigError("name: lower-case letters, digits and '-', at most 32 characters")
    asked = read_nodes(cfg)
    cpus, mode = read_cpus(cfg, asked, host)
    storage = read_storage(cfg)
    check_memory(asked, storage, host)
    cpu = read_cpu_settings(cfg, asked, cpus, mode)
    link = read_link(cfg, system)
    emulation = read_emulation(cfg, mode)

    if asked.cpus_each is None:
        placed, shares = place(asked.shares, cpus, host.places, asked.placement, mode), asked.shares
    else:
        placed, shares = place_given(asked.cpus_each, cpus)
    try:
        links = network.build(asked.count)
    except ValueError as e:
        raise ConfigError(f"network: {e}") from e
    groups: tuple[RdtGroup, ...] = ()
    group_of: list[str] | list[None] = [None] * asked.count
    if emulation.rdt:
        groups, group_of = rdt_groups(placed, [asked.profiles[x] for x in asked.named], host, emulation.dilation)
    nodes = tuple(
        Node(
            id=i,
            ns=node_name(i),
            cpus=fmt_list(placed[i]),
            share=float(shares[i]),
            memory=asked.profiles[asked.named[i]].memory,
            profile=asked.named[i],
            ip=links[i].node.ip,
            gateway=links[i].router.ip,
            storage=f"{storage.dir}/{node_name(i)}" if storage else None,
            rdt=group_of[i],
        )
        for i in range(asked.count)
    )
    return Cluster(
        name=name,
        links=links,
        link=link,
        shaping=network.dilate(link, emulation.dilation),
        profiles=tuple(asked.profiles.values()),
        dilation=emulation.dilation,
        rdt=groups,
        burn=tuple(sorted({c for x in placed for c in x})) if emulation.burn else (),
        cpu=cpu,
        nodes=nodes,
        storage=storage,
    )
