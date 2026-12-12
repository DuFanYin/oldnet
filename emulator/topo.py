"""Read an experiment config and work out the nodes, their network (emulator/network.py) and CPUs.

build() is pure: the container's limits and the CPU topology come in as
arguments, so a config can be checked without touching the system.
"""
import re
import tomllib

from emulator import cpus as cpumod
from emulator import network
from emulator.devices import DEVICES
from emulator.stats import fmt_list, parse_list

IMPLS = ("netem",)
PLACEMENTS = ("ccd", "spread", "pack", "interleave")
CPU_MODES = ("pin", "quota")
MAX_NODES = 4096

# Built-in node profiles: host CPUs, memory, and the machine the node stands for (emulator/devices.py),
# whose memory bandwidth resctrl caps; a profile can give mem_bw (GB/s) instead. Decode is bound by
# it, and `uv run -m emulator.validate calib` compares it with what a node really gets on this host to pick the
# time dilation.
PROFILES = {
    "pi4": {"cpu": 0.25, "memory": "900M", "device": "pi4"},
    "zero2w": {"cpu": 0.25, "memory": "350M", "device": "zero2w"},
    "duo256m": {"cpu": 0.25, "memory": "200M", "device": "duo256m"},
    "pi5": {"cpu": 0.5, "memory": "1G", "device": "pi5"},
    "laptop": {"cpu": 1, "memory": "2G", "device": "laptop"},
}
# Scheduler slice for node tasks unless the config says otherwise. With HZ=1000 a
# 0.3 ms slice gives 1 ms turns between busy nodes on a CPU (docs/results/emulator-checks.md, scheduling).
DEFAULT_SLICE = "0.3ms"
MAX_DILATION = 100

# resctrl (AMD L3 QoS): 16 classes of service, one kept by the root group; a bandwidth limit
# applies to all the threads of a class on one CCD together; L3 has 16 ways of 2 MB per CCD.
RDT_GROUPS = 15
RDT_SUPPLY_GBS = 50     # what all of a CCD's groups may draw at once, under its ~55 GB/s
L3_WAYS = 16
L3_WAY_KIB = 2048

_RATE = re.compile(r"^\d+(\.\d+)?(bit|kbit|mbit|gbit)$")
_TIME = re.compile(r"^\d+(\.\d+)?(us|ms)$")
_PCT = re.compile(r"^\d+(\.\d+)?%$")
_SIZE = re.compile(r"^(\d+)([KMG])$")


class ConfigError(Exception):
    pass


def _size(s, where):
    m = _SIZE.match(str(s))
    if not m:
        raise ConfigError(f"{where}: {s!r}, expected e.g. 512M or 1G")
    return int(m.group(1)) << {"K": 10, "M": 20, "G": 30}[m.group(2)]


def time_us(s):
    v = float(s[:-2])
    return v * 1000 if s.endswith("ms") else v


def _link(spec, where, default_rate):
    if not isinstance(spec, dict):
        raise ConfigError(f"{where}: expected a table")
    unknown = set(spec) - {"rate", "delay", "jitter", "loss"}
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    link = {"rate": spec.get("rate", default_rate), "delay": spec.get("delay", "0ms"),
            "jitter": spec.get("jitter", "0ms"), "loss": spec.get("loss", "0%")}
    if not _RATE.match(link["rate"]):
        raise ConfigError(f"{where}.rate: {link['rate']!r}, expected e.g. 1gbit")
    for k in ("delay", "jitter"):
        if not _TIME.match(link[k]):
            raise ConfigError(f"{where}.{k}: {link[k]!r}, expected e.g. 0.2ms or 50us")
    if not _PCT.match(link["loss"]):
        raise ConfigError(f"{where}.loss: {link['loss']!r}, expected e.g. 0%")
    return link


def _profile(name, prof):
    """a profile with its device's memory bandwidth as mem_bw, and its core's cache as cache_kib"""
    prof = dict(prof)
    device = prof.pop("device", None)
    if device is not None:
        if device not in DEVICES:
            raise ConfigError(f"profiles.{name}.device: {device!r}, known: {', '.join(DEVICES)}")
        if "mem_bw" in prof:
            raise ConfigError(f"profiles.{name}: device or mem_bw, not both")
        prof["mem_bw"] = DEVICES[device].mem_bw
        prof["cache_kib"] = DEVICES[device].cache_kib
    return prof


def l3_ways_of(cache_kib, where):
    """the ways of L3 that hold a core's cache of cache_kib: resctrl gives whole ways, so the least that hold it
    (a cache under one way gets one, more than the device's)"""
    if not cache_kib > 0:
        raise ConfigError(f"{where}: a cache of {cache_kib} KiB")
    return -(-cache_kib // L3_WAY_KIB)


def rate_bps(s):
    v, unit = re.match(r"^(\d+(?:\.\d+)?)(bit|kbit|mbit|gbit)$", s).groups()
    return float(v) * {"bit": 1, "kbit": 1e3, "mbit": 1e6, "gbit": 1e9}[unit]


def dilate(link, f):
    """A link as tc should shape it when time runs f times slower: delays x f, rate / f."""
    return {"rate": f"{rate_bps(link['rate']) / f:.0f}bit",
            "delay": f"{time_us(link['delay']) * f:.1f}us",
            "jitter": f"{time_us(link['jitter']) * f:.1f}us",
            "loss": link["loss"]}


def rdt_groups(nodes, cpu_info, profiles, dilation, l3_ways):
    """resctrl groups that cap every node's memory bandwidth at mem_bw / dilation, and its L3 share.

    Nodes pinned to the same CPUs never run at the same time, so one group per CPU set caps
    whichever of them runs. A group's limit is per CCD, so group k holds the k-th CPU set of
    every CCD. Sets node["rdt"] to the group's name."""
    sets = {}                                     # cpus -> (ccd, first cpu, nodes)
    for n in nodes:
        cpus = parse_list(n["cpus"])
        ccds = {cpu_info[c][0] for c in cpus}
        if len(ccds) > 1:
            raise ConfigError(f"emulation.rdt: node {n['id']} spans CCDs {sorted(ccds)}")
        sets.setdefault(n["cpus"], (ccds.pop(), cpus[0], []))[2].append(n)
    by_ccd = {}
    for key, (ccd, first, _) in sets.items():
        by_ccd.setdefault(ccd, []).append((first, key))
    slots = max(len(v) for v in by_ccd.values())
    if slots > RDT_GROUPS:
        raise ConfigError(f"emulation.rdt: {slots} CPU sets on one CCD, at most {RDT_GROUPS} "
                          f"(16 classes of service, one is the root group's)")
    if slots * l3_ways > L3_WAYS:
        raise ConfigError(f"emulation.l3_ways: {slots} groups x {l3_ways} ways > {L3_WAYS}")
    groups = [{"name": f"oldnet-g{k}", "domains": {}} for k in range(slots)]
    for ccd, keys in sorted(by_ccd.items()):
        total = 0.0
        for k, (_, key) in enumerate(sorted(keys)):
            ns = sets[key][2]
            gbs = max(profiles[n["profile"]].get("mem_bw", 0) for n in ns) / dilation
            if gbs <= 0:
                raise ConfigError(f"emulation.rdt: profile {ns[0]['profile']!r} has no mem_bw")
            total += gbs
            mask = ((1 << l3_ways) - 1) << (k * l3_ways)
            groups[k]["domains"][ccd] = {"mb": max(1, round(gbs * 8)), "l3": f"{mask:x}", "gbs": round(gbs, 3)}
            for n in ns:
                n["rdt"] = groups[k]["name"]
        if total > RDT_SUPPLY_GBS:
            raise ConfigError(f"emulation.rdt: CCD {ccd} groups may draw {total:.1f} GB/s at once, more than "
                              f"{RDT_SUPPLY_GBS}; raise emulation.dilation")
    return {"groups": groups, "l3_ways": l3_ways}


def load(path, limits, cpu_info):
    with open(path, "rb") as f:
        return build(tomllib.load(f), limits, cpu_info)


def build(cfg, limits, cpu_info):
    """limits: {"cpus": [allowed logical CPUs], "memory": bytes or None};
    cpu_info: cpus.topology() for those CPUs."""
    unknown = set(cfg) - {"name", "nodes", "profiles", "network", "cpu", "emulation"}
    if unknown:
        raise ConfigError(f"unknown sections {sorted(unknown)}")
    name = cfg.get("name")
    if not name or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", name):
        raise ConfigError("name: lower-case letters, digits and '-', at most 32 characters")

    # nodes and profile
    nodes_cfg = cfg.get("nodes", {})
    count = nodes_cfg.get("count")
    if not isinstance(count, int) or not 1 <= count <= MAX_NODES:
        raise ConfigError(f"nodes.count: an integer from 1 to {MAX_NODES}")
    profiles = {k: _profile(k, v) for k, v in {**PROFILES, **cfg.get("profiles", {})}.items()}
    pname = nodes_cfg.get("profile", "pi5")
    if pname not in profiles:
        raise ConfigError(f"nodes.profile: {pname!r}, known: {', '.join(sorted(profiles))}")
    prof = profiles[pname]
    try:
        share = cpumod.share_of(prof["cpu"])
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise ConfigError(f"profiles.{pname}.cpu: {e}") from e
    mem = _size(prof.get("memory", "1G"), f"profiles.{pname}.memory")
    # optional head: node 0 stands for a bigger machine (it coordinates, holds what does not split)
    head = nodes_cfg.get("head")
    hshare, hmem = None, None
    if head is not None:
        if head not in profiles:
            raise ConfigError(f"nodes.head: {head!r}, known: {', '.join(sorted(profiles))}")
        try:
            hshare = cpumod.share_of(profiles[head]["cpu"])
        except (KeyError, ValueError, ZeroDivisionError) as e:
            raise ConfigError(f"profiles.{head}.cpu: {e}") from e
        if hshare < 1:
            raise ConfigError(f"nodes.head: profile {head!r} must have whole CPUs (the head gets its own)")
        hmem = _size(profiles[head].get("memory", "1G"), f"profiles.{head}.memory")
        if count < 2:
            raise ConfigError("nodes.head needs nodes.count of at least 2")
    placement = nodes_cfg.get("placement", "ccd")
    if placement not in PLACEMENTS:
        raise ConfigError(f"nodes.placement: {placement!r}, one of {', '.join(PLACEMENTS)}")

    # CPUs for this experiment, inside the container's cpuset
    want = parse_list(nodes_cfg["cpus"]) if "cpus" in nodes_cfg else list(limits["cpus"])
    outside = sorted(set(want) - set(limits["cpus"]))
    if outside:
        raise ConfigError(f"nodes.cpus: {fmt_list(outside)} are outside the container's cpuset "
                          f"{fmt_list(limits['cpus'])}; widen it with docker update --cpuset-cpus")
    workers = count - 1 if head else count
    need = workers * share + (hshare or 0)
    if need > len(want):
        raise ConfigError(f"{count} nodes need {float(need):g} CPUs, but only "
                          f"{len(want)} are available ({fmt_list(want)})")
    total_mem = workers * mem + (hmem or 0)
    if limits.get("memory") and total_mem > limits["memory"]:
        raise ConfigError(f"{count} nodes need {total_mem >> 20} MiB, more than the "
                          f"container's {limits['memory'] >> 20} MiB")

    cpu_cfg = cfg.get("cpu", {})
    mode = cpu_cfg.get("mode", "pin")
    if mode not in CPU_MODES:
        raise ConfigError(f"cpu.mode: {mode!r}, one of {', '.join(CPU_MODES)}")
    slice_us = 0
    slice_s = cpu_cfg.get("slice", DEFAULT_SLICE)
    if slice_s != "default":                      # "default": the kernel's own slice
        if not _TIME.match(slice_s):
            raise ConfigError(f"cpu.slice: {slice_s!r}, expected default or e.g. 0.3ms")
        slice_us = int(time_us(slice_s))
        if not 100 <= slice_us <= 100000:
            raise ConfigError(f"cpu.slice: {slice_s!r}, the kernel takes 0.1 ms to 100 ms")
    period_us = 0
    if mode == "quota":
        # cgroup v2: quota >= 1 ms, so the period must be at least 1 ms / share
        period_us = max(int(1000 / share) if share < 1 else 1000,
                        int(time_us(cpu_cfg.get("period", "10ms"))))

    # network (emulator/network.py)
    net = cfg.get("network", {})
    unknown = set(net) - {"impl", "topology", "access", "leaf_size", "leaves", "spines", "fabric", "initcwnd"}
    if unknown:
        raise ConfigError(f"network: unknown keys {sorted(unknown)}")
    topology = net.get("topology", "star")
    if topology not in network.TOPOLOGIES:
        raise ConfigError(f"network.topology: {topology!r}, one of {', '.join(network.TOPOLOGIES)}")
    impl = net.get("impl", "netem")
    if impl not in IMPLS:
        raise ConfigError(f"network.impl: {impl!r}, supported: {', '.join(IMPLS)}")
    access = _link(net.get("access", {}), "network.access", "1gbit")
    initcwnd = net.get("initcwnd")      # segments; None keeps Linux's (10)
    if initcwnd is not None and (type(initcwnd) is not int or not 1 <= initcwnd <= 1024):
        raise ConfigError("network.initcwnd: an integer from 1 to 1024 (segments)")
    leaf_size, leaves, spines, fabric = count, None, 0, None
    if topology != "star":
        if "leaves" in net:
            leaves = net["leaves"]
            if "leaf_size" in net:
                raise ConfigError("network: leaf_size or leaves, not both")
            if (not isinstance(leaves, list) or len(leaves) != count or any(type(x) is not int for x in leaves)
                    or sorted(set(leaves)) != list(range(max(leaves, default=-1) + 1))):
                raise ConfigError(f"network.leaves: each of the {count} nodes' access switch, 0, 1, ..., "
                                  f"every one with a node")
            n_leaves = max(leaves) + 1
        else:
            leaf_size = net.get("leaf_size")
            if not isinstance(leaf_size, int) or leaf_size < 1 or count % leaf_size:
                raise ConfigError(f"network.leaf_size: must divide nodes.count ({count})")
            n_leaves = count // leaf_size
        fabric = _link(net.get("fabric", {}), "network.fabric", "10gbit")
        if topology == "ring" and n_leaves < 3:
            raise ConfigError("network: a ring needs at least 3 access switches")
    if topology == "leaf-spine":
        spines = net.get("spines")
        if not isinstance(spines, int) or not 1 <= spines <= 64:
            raise ConfigError("network.spines: an integer from 1 to 64")
    elif "spines" in net:
        raise ConfigError("network.spines: only for leaf-spine")
    if topology == "star" and ("leaf_size" in net or "leaves" in net or "fabric" in net):
        raise ConfigError("network: a star has one access switch, no leaf_size, leaves or fabric")

    # time dilation: links run f times slower in wall-clock time, so that compute and
    # communication keep the ratio they have on the machines the nodes stand for
    emu = cfg.get("emulation", {})
    unknown = set(emu) - {"dilation", "rdt", "l3_ways", "burn"}
    if unknown:
        raise ConfigError(f"emulation: unknown keys {sorted(unknown)}")
    dilation = emu.get("dilation", 1)
    if not isinstance(dilation, (int, float)) or not 1 <= dilation <= MAX_DILATION:
        raise ConfigError(f"emulation.dilation: a number from 1 to {MAX_DILATION}")
    use_rdt = emu.get("rdt", False)
    # L3 a node: the config's, or else its device's core's cache (emulator/devices.py: the padding's too)
    caches = [p["cache_kib"] for p in (prof, profiles[head] if head else None) if p and "cache_kib" in p]
    if "l3_ways" in emu:
        l3_ways = emu["l3_ways"]
    else:
        l3_ways = l3_ways_of(max(caches), "emulation.l3_ways") if use_rdt and caches else 1
    if use_rdt and mode != "pin":
        raise ConfigError("emulation.rdt needs cpu.mode pin (groups follow the CPUs nodes are pinned to)")
    if not isinstance(l3_ways, int) or not 1 <= l3_ways <= L3_WAYS:
        raise ConfigError(f"emulation.l3_ways: an integer from 1 to {L3_WAYS}")
    burn = emu.get("burn", False)
    if burn and mode != "pin":
        raise ConfigError("emulation.burn needs cpu.mode pin (a burner on each of the nodes' CPUs)")

    if head and mode == "pin":
        head_cpus = cpumod.order(want, cpu_info, placement)[:int(hshare)]
        rest = [c for c in want if c not in head_cpus]
        placed = [head_cpus] + cpumod.place(workers, share, rest, cpu_info, placement, mode)
    else:
        placed = cpumod.place(count, share, want, cpu_info, placement, mode)
    nodes = []
    for i in range(count):
        nodes.append({
            "id": i,
            "ns": f"n{i}",            # network namespace and cgroup name
            "cpus": fmt_list(placed[i]),
            "profile": head if head and i == 0 else pname,
            "share": float(hshare if head and i == 0 else share),
            "memory": hmem if head and i == 0 else mem,
        })

    try:
        graph = network.build(topology, nodes, leaf_size, spines, access, fabric, lambda ln: dilate(ln, dilation),
                              leaves)
    except ValueError as e:
        raise ConfigError(f"network: {e}") from e
    rdt = rdt_groups(nodes, cpu_info, profiles, dilation, l3_ways) if use_rdt else None

    warnings = []
    if placement == "ccd" and mode == "pin":
        for x in range(graph["leaves"]):
            ccds = {cpu_info[c][0] for n in nodes if n["leaf"] == x for c in parse_list(n["cpus"])}
            if len(ccds) > 1:
                warnings.append(f"access switch {x}'s nodes span CCDs {sorted(ccds)}")

    return {
        "name": name,
        "impl": impl,
        **graph,
        "access": access,
        "fabric": fabric,
        "initcwnd": initcwnd,
        "profile": {"name": pname, "cpu": float(share), "memory": mem, "mem_bw": prof.get("mem_bw")},
        "head": {"name": head, "cpu": float(hshare), "memory": hmem} if head else None,
        "dilation": float(dilation),
        "rdt": rdt,
        "burn": sorted({c for n in nodes for c in parse_list(n["cpus"])}) if burn else [],
        "cpu": {"mode": mode, "placement": placement, "cpus": fmt_list(want),
                "slice_us": slice_us, "period_us": period_us},
        "nodes": nodes,
        "warnings": warnings,
    }
