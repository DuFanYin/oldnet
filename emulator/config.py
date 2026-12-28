"""Configs and the layout they make, pure: a config (a dict, the TOML's shape) and the host's facts (emulator/host.py)
make the emulated cluster (build()): every node's name, CPUs, memory, address and resctrl group, every link's ends and
shaping (emulator/network.py), the resctrl groups, the burners' CPUs, the nodes' storage (emulator/storage.py). The
one place that says how nodes are laid onto
CPUs, what the emulator's cgroups and resctrl groups are named and how they are told from others', and the configs the
code makes (nodes_config(); wan32(), the reference config), with the TOML that records one next to its results.

build() is pure: the container's limits, the CPU topology and the system's link come in as arguments, so a config can be
checked without touching the system.
"""
import json
import math
import re
from fractions import Fraction

from emulator import network
from emulator.host import CCD0, RDT_GROUPS, RDT_SUPPLY_GBS, STREAM32_GBS, fmt_list, parse_list

PLACEMENTS = ("ccd", "spread")
PROFILE_KEYS = ("cpu", "memory", "mem_bw")
CPU_MODES = ("pin", "quota")
MAX_NODES = 4096

# Built-in node profiles: what a node gets of the host, its share of a CPU and its memory, and the memory bandwidth
# (GB/s) resctrl caps it at (with emulation.rdt). A config names one for all its nodes, or one a node (nodes.profile).
# pi5: a Raspberry Pi 5's 10 GB/s, which decode is bound by; `uv run -m emulator.validate calib` compares it with what a
# node really gets on this host to pick the time dilation.
PROFILES = {
    "pi5": {"cpu": 0.5, "memory": "1G", "mem_bw": 10},
}
# Scheduler slice for node tasks unless the config says otherwise. With HZ=1000 a
# 0.3 ms slice gives 1 ms turns between busy nodes on a CPU (uv run -m emulator.validate measures it: scheduling).
DEFAULT_SLICE = "0.3ms"
MAX_DILATION = 100

_SIZE = re.compile(r"^(\d+)([KMG])$")

# The names of what the emulator makes on the host, and the rules that tell them from others': a node's network
# namespace and cgroup n<i>, a burner's cgroup burn<cpu> (under the nodes' cgroup); its resctrl groups oldnet-g<k>
# (another OldNet on the same host names its groups the same way)
CGROUP_RE = re.compile(r"n\d+|burn\d+")
BURNER_RE = re.compile(r"burn(\d+)")
GROUP_RE = re.compile(r"^oldnet-g\d+$")


def node_name(i):
    return f"n{i}"


def burner_cgroup(cpu):
    return f"burn{cpu}"


def rdt_group_name(k):
    return f"oldnet-g{k}"


class ConfigError(Exception):
    pass


def _size(s, where):
    m = _SIZE.match(str(s))
    if not m:
        raise ConfigError(f"{where}: {s!r}, expected e.g. 512M or 1G")
    return int(m.group(1)) << {"K": 10, "M": 20, "G": 30}[m.group(2)]


# ---- where nodes go: CPUs in the order nodes are laid onto them (each CPU's CCD and core: emulator/host.py,
# ccd_and_core_of). In pin mode each node is pinned to one logical CPU (several nodes per CPU when a node gets less
# than a whole CPU) or to several CPUs (when it gets more), or to the CPUs the config gives it (nodes.cpus_each); in
# quota mode every node may run on all the experiment's CPUs and cpu.max limits it.

def order(cpus, info, placement):
    """Logical CPUs in the order nodes are laid onto them.

    ccd:       both threads of a core next to each other, cores in order, CCD by CCD
    spread:    first thread of every core, then the second threads
    """
    by_core = {}
    for c in sorted(cpus):
        by_core.setdefault(info[c][:2], []).append(c)
    cores = sorted(by_core)                       # (ccd, core) in order
    if placement == "ccd":
        return [c for k in cores for c in by_core[k]]
    if placement == "spread":
        width = max(len(v) for v in by_core.values())
        return [by_core[k][t] for t in range(width) for k in cores if t < len(by_core[k])]
    raise ValueError(placement)


def laid(shares):
    """Where each node begins along the CPUs laid end to end, and where the last ends: nodes of less than a CPU side by
    side on one while it has room for them, a node of whole CPUs on CPUs of its own. shares: share_of()'s, by node"""
    begins, at = [], Fraction(0)
    for share in shares:
        if at % 1 + min(share, 1) > 1:            # no room on what is left of this CPU
            at = Fraction(math.ceil(at))
        begins.append(at)
        at += share
    return begins, at


def place(shares, cpus, info, placement, mode):
    """Per-node CPU lists; shares: each node's CPU share (a Fraction)."""
    if mode == "quota":
        return [list(cpus)] * len(shares)
    seq = order(cpus, info, placement)
    return [seq[int(at):int(at) + max(1, int(share))] for at, share in zip(laid(shares)[0], shares, strict=True)]


def share_of(value):
    """CPU share from the config: 1/k or a whole number of CPUs."""
    f = Fraction(value).limit_denominator(1024)
    if f <= 0:
        raise ValueError("must be positive")
    if f < 1 and f.numerator != 1:
        raise ValueError("below 1 it must be 1/k (0.5, 0.25, 0.125, ...) so nodes divide CPUs evenly")
    if f >= 1 and f.denominator != 1:
        raise ValueError("above 1 it must be a whole number of CPUs")
    return f


def rdt_groups(nodes, cpu_info, profile_of, dilation):
    """resctrl groups that cap every node's memory bandwidth at its profile's mem_bw / dilation (profile_of: by node),
    and its L3 share (a way of 2 MB a group).

    Nodes pinned to the same CPUs never run at the same time, so one group per CPU set caps
    whichever of them runs, all alike. A group's limit is per CCD, so group k holds the k-th CPU set of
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
    groups = [{"name": rdt_group_name(k), "ccds": {}} for k in range(slots)]
    for ccd, keys in sorted(by_ccd.items()):
        total = 0.0
        for k, (_, key) in enumerate(sorted(keys)):
            ns = sets[key][2]
            of = [profile_of[n["id"]] for n in ns]
            gbs = (of[0]["mem_bw"] or 0) / dilation
            if gbs <= 0:
                raise ConfigError(f"emulation.rdt: profile {of[0]['name']!r} has no mem_bw")
            if any(p["mem_bw"] != of[0]["mem_bw"] for p in of):
                raise ConfigError(f"emulation.rdt: nodes of unlike mem_bw on CPUs {key}, which have one cap")
            total += gbs
            mask = 1 << k
            groups[k]["ccds"][ccd] = {"mb": max(1, round(gbs * 8)), "l3": f"{mask:x}", "gbs": round(gbs, 3)}
            for n in ns:
                n["rdt"] = groups[k]["name"]
        if total > RDT_SUPPLY_GBS:
            raise ConfigError(f"emulation.rdt: CCD {ccd} groups may draw {total:.1f} GB/s at once, more than "
                              f"{RDT_SUPPLY_GBS}; raise emulation.dilation")
    return {"groups": groups}


def build(cfg, limits, cpu_info, link):
    """limits: {"cpus": [allowed logical CPUs], "memory": bytes or None}; cpu_info: emulator.host.ccd_and_core_of() for
    those CPUs; link: the system's (emulator.system_link()), a node's unless the config gives its own."""
    unknown = set(cfg) - {"name", "nodes", "profiles", "network", "cpu", "emulation", "storage"}
    if unknown:
        raise ConfigError(f"unknown sections {sorted(unknown)}")
    name = cfg.get("name")
    if not name or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", name):
        raise ConfigError("name: lower-case letters, digits and '-', at most 32 characters")

    # nodes and their profiles
    nodes_cfg = cfg.get("nodes", {})
    count = nodes_cfg.get("count")
    if not isinstance(count, int) or not 1 <= count <= MAX_NODES:
        raise ConfigError(f"nodes.count: an integer from 1 to {MAX_NODES}")
    profiles = {**PROFILES, **cfg.get("profiles", {})}
    named = nodes_cfg.get("profile", "pi5")       # every node's, or a list, one a node
    named = named if isinstance(named, list) else [named] * count
    if len(named) != count:
        raise ConfigError(f"nodes.profile: a profile's name, or a list of {count}, one a node")
    each = nodes_cfg.get("cpus_each")
    if each is not None and (not isinstance(each, list) or len(each) != count):
        raise ConfigError(f"nodes.cpus_each: a list of {count} CPU lists, one a node")
    known, share = {}, {}                         # of the profiles there are nodes of
    for pname in dict.fromkeys(named):
        if pname not in profiles:
            raise ConfigError(f"nodes.profile: {pname!r}, known: {', '.join(sorted(profiles))}")
        prof = profiles[pname]
        unknown = set(prof) - set(PROFILE_KEYS)
        if unknown:
            raise ConfigError(f"profiles.{pname}: unknown keys {sorted(unknown)}, known: {', '.join(PROFILE_KEYS)}")
        try:
            share[pname] = share_of(prof["cpu"]) if each is None else None
        except (KeyError, ValueError, ZeroDivisionError) as e:
            raise ConfigError(f"profiles.{pname}.cpu: {e}") from e
        known[pname] = {"name": pname, "cpu": None if each is not None else float(share[pname]),
                        "memory": _size(prof.get("memory", "1G"), f"profiles.{pname}.memory"),
                        "mem_bw": prof.get("mem_bw")}
    placement = nodes_cfg.get("placement", "ccd") if each is None else "given"
    if each is None and placement not in PLACEMENTS:
        raise ConfigError(f"nodes.placement: {placement!r}, one of {', '.join(PLACEMENTS)}")

    # CPUs for this experiment, inside the container's cpuset
    want = parse_list(nodes_cfg["cpus"]) if "cpus" in nodes_cfg else list(limits["cpus"])
    outside = sorted(set(want) - set(limits["cpus"]))
    if outside:
        raise ConfigError(f"nodes.cpus: {fmt_list(outside)} are outside the container's cpuset "
                          f"{fmt_list(limits['cpus'])}; widen it with docker update --cpuset-cpus")
    cpu_cfg = cfg.get("cpu", {})
    mode = cpu_cfg.get("mode", "pin")
    if mode not in CPU_MODES:
        raise ConfigError(f"cpu.mode: {mode!r}, one of {', '.join(CPU_MODES)}")
    if each is None:
        shares = [share[pname] for pname in named]
        need = sum(shares) if mode == "quota" else laid(shares)[1]
        if need > len(want):
            raise ConfigError(f"{count} nodes need {float(need):g} CPUs, but only "
                              f"{len(want)} are available ({fmt_list(want)})")
    # storage (emulator/storage.py): a memory file system a node, its pages the node's cgroup's
    storage = cfg.get("storage")
    if storage is not None:
        if not isinstance(storage, dict) or set(storage) != {"dir", "each"}:
            raise ConfigError("storage: dir, where the nodes' storages are mounted, and each, the size of one")
        if not isinstance(storage["dir"], str) or not storage["dir"].startswith("/"):
            raise ConfigError(f"storage.dir: {storage['dir']!r}, expected an absolute path")
        storage = {"dir": storage["dir"].rstrip("/"), "each": _size(storage["each"], "storage.each")}
    total_mem = sum(known[pname]["memory"] for pname in named) + count * (storage["each"] if storage else 0)
    if limits.get("memory") and total_mem > limits["memory"]:
        raise ConfigError(f"{count} nodes need {total_mem >> 20} MiB, more than the "
                          f"container's {limits['memory'] >> 20} MiB")

    slice_us = 0
    slice_s = cpu_cfg.get("slice", DEFAULT_SLICE)
    if slice_s != "default":                      # "default": the kernel's own slice
        if not network.TIME.match(slice_s):
            raise ConfigError(f"cpu.slice: {slice_s!r}, expected default or e.g. 0.3ms")
        slice_us = int(network.time_us(slice_s))
        if not 100 <= slice_us <= 100000:
            raise ConfigError(f"cpu.slice: {slice_s!r}, the kernel takes 0.1 ms to 100 ms")
    if each is not None and mode != "pin":
        raise ConfigError("nodes.cpus_each needs cpu.mode pin")
    period_us = 0
    if mode == "quota":
        # cgroup v2: quota >= 1 ms, so the period must be at least 1 ms / the least share
        period_us = max(int(1000 / min(shares)) if min(shares) < 1 else 1000,
                        int(network.time_us(cpu_cfg.get("period", "10ms"))))

    # network (emulator/network.py)
    net = cfg.get("network", {})
    try:
        link = network.link_of(net, link)
    except ValueError as e:
        raise ConfigError(str(e)) from e

    # time dilation: links run f times slower in wall-clock time, so that compute and
    # communication keep the ratio they have on the machines the nodes stand for
    emu = cfg.get("emulation", {})
    unknown = set(emu) - {"dilation", "rdt", "burn"}
    if unknown:
        raise ConfigError(f"emulation: unknown keys {sorted(unknown)}")
    dilation = emu.get("dilation", 1)
    if not isinstance(dilation, (int, float)) or not 1 <= dilation <= MAX_DILATION:
        raise ConfigError(f"emulation.dilation: a number from 1 to {MAX_DILATION}")
    use_rdt = emu.get("rdt", False)
    if use_rdt and mode != "pin":
        raise ConfigError("emulation.rdt needs cpu.mode pin (groups follow the CPUs nodes are pinned to)")
    burn = emu.get("burn", False)
    if burn and mode != "pin":
        raise ConfigError("emulation.burn needs cpu.mode pin (a burner on each of the nodes' CPUs)")

    if each is None:
        placed = place(shares, want, cpu_info, placement, mode)
    else:
        try:
            placed = [parse_list(str(x)) for x in each]
        except ValueError as e:
            raise ConfigError(f"nodes.cpus_each: {e}") from e
        outside = sorted({c for x in placed for c in x} - set(want))
        if outside or not all(placed):
            raise ConfigError(f"nodes.cpus_each: every node some of nodes.cpus {fmt_list(want)}, "
                              f"not {fmt_list(outside)}")
        on = {}
        for x in placed:
            on[tuple(x)] = on.get(tuple(x), 0) + 1
        shares = [Fraction(len(x), on[tuple(x)]) for x in placed]    # each node's of its CPUs, all of them running
    nodes = []
    for i in range(count):
        nodes.append({
            "id": i,
            "ns": node_name(i),       # network namespace and cgroup name
            "cpus": fmt_list(placed[i]),
            "share": float(shares[i]),
            "memory": known[named[i]]["memory"],
        } | ({"profile": named[i]} if len(known) > 1 else {}) |
            ({"storage": f"{storage['dir']}/{node_name(i)}"} if storage else {}))

    try:
        graph = network.build(nodes)
    except ValueError as e:
        raise ConfigError(f"network: {e}") from e
    rdt = rdt_groups(nodes, cpu_info, [known[pname] for pname in named], dilation) if use_rdt else None

    return {
        "name": name,
        **graph,
        "link": link,
        "shaping": network.dilate(link, dilation),
        **({"profile": known[named[0]]} if len(known) == 1 else {"profiles": known}),     # profiles_of() reads it
        "dilation": float(dilation),
        "rdt": rdt,
        "burn": sorted({c for n in nodes for c in parse_list(n["cpus"])}) if burn else [],
        "cpu": {"mode": mode, "placement": placement, "cpus": fmt_list(want),
                "slice_us": slice_us, "period_us": period_us},
        "nodes": nodes,
    } | ({"storage": storage} if storage else {})


def profiles_of(cluster):
    """[(a profile, the ids of the nodes of it)] of a cluster's: its one "profile", or its "profiles" by the name each
    node has as its "profile\""""
    if "profile" in cluster:
        return [(cluster["profile"], [n["id"] for n in cluster["nodes"]])]
    return [(p, [n["id"] for n in cluster["nodes"] if n["profile"] == name]) for name, p in cluster["profiles"].items()]


# ---- the configs the code makes, and the TOML that records one

DILATION = 4            # pi5-class nodes: 15 x 10 GB/s / 4 = 37.5 GB/s, under what CCD 0 supplies at once
# wan32()'s, 5.7: links run as much slower as a node of it, with all 32 streaming at once, gets less than a Pi 5 of
# memory's bandwidth. Right only when all nodes run at once: two nodes share each thread there, too many for per-node
# resctrl caps.
WAN32_DILATION = round(PROFILES["pi5"]["mem_bw"] / STREAM32_GBS, 1)


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise TypeError(v)


def to_toml(cfg):
    lines = [f"{k} = {toml_value(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {toml_value(vv)}" for kk, vv in v.items()]
    return "\n".join(lines) + "\n"


def nodes_config(name, count, profile, cpus=CCD0, placement="ccd", mode="pin", slice=None, dilation=1, rdt=False,
                 burn=False, network=None, cpus_each=None, storage=None, profiles=None):
    """A config of count nodes of profile (a built-in one's name, or its own: {"cpu": a share of a CPU, "memory": e.g.
    "512M", "mem_bw": GB/s}; or a list, each node's by name, of profiles, {name: its own}) on cpus, laid out by
    placement (or node i on the CPUs cpus_each[i]); CPUs pinned or shared by quota (mode), the scheduler's slice (None:
    DEFAULT_SLICE), the time dilated, the memory bandwidth capped by resctrl at the profile's / dilation (rdt), a burner
    on each node's CPU (burn); the system's network, with what network gives instead ({"delay": "0ms", "loss": "1%"},
    ...); a storage each with storage ({"dir": where they are mounted, "each": the size of one, e.g. "16M"}: a memory
    file system, emulator/storage.py)."""
    if isinstance(profile, dict):
        profile, profiles = "node", {"node": profile}
    if isinstance(profile, list) and len(set(profile)) == 1:      # all alike: said once
        profile = profile[0]
    nodes = {"count": count, "profile": profile, "cpus": cpus}
    nodes |= {"placement": placement} if cpus_each is None else {"cpus_each": list(cpus_each)}
    cfg = {"name": name, "nodes": nodes}
    if profiles:
        cfg["profiles"] = {name: dict(p) for name, p in profiles.items()}
    cfg["cpu"] = {"mode": mode} | ({"slice": slice} if slice else {})
    cfg["emulation"] = {"dilation": dilation, "rdt": rdt, "burn": burn}
    if network:
        cfg["network"] = dict(network)
    if storage:
        cfg["storage"] = dict(storage)
    return cfg


def wan32(dilation=WAN32_DILATION, cpus=CCD0):
    """The emulator's reference config: 32 pi5 nodes (half a CPU each, two per thread) on CCD 0, on the system's
    network, at its time dilation unless another is given (named for it then). What `emulator check` and `up` take
    without a config, and the emulator's own checks (emulator.validate), which may put it on other CPUs."""
    return nodes_config("wan32" if dilation == WAN32_DILATION else f"wan32-d{dilation:g}".replace(".", "p"), 32, "pi5",
                        cpus, dilation=dilation)
