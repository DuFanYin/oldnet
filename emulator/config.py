"""Configs and the layout they make, pure: a config (a dict, the TOML's shape) and the host's facts (emulator/host.py)
make the emulated cluster (build()): every node's name, CPUs, memory, address and resctrl group, every link's ends and
shaping (emulator/network.py), the resctrl groups, the burners' CPUs. The one place that says how nodes are laid onto
CPUs, what the emulator's cgroups and resctrl groups are named and how they are told from others', and the configs the
code makes (wan32(), the reference config; nodes_config()), with the TOML that records one next to its results.

build() is pure: the container's limits and the CPU topology come in as arguments, so a config can be checked without
touching the system.
"""
import json
import re
from fractions import Fraction

from emulator import network
from emulator.devices import DEVICES
from emulator.host import fmt_list, parse_list

PLACEMENTS = ("ccd", "spread", "interleave")
CPU_MODES = ("pin", "quota")
MAX_NODES = 4096

# Built-in node profiles: host CPUs, memory, and the machine the node stands for (emulator/devices.py),
# whose memory bandwidth resctrl caps; a profile can give mem_bw (GB/s) instead. Decode is bound by
# it, and `uv run -m emulator.validate calib` compares it with what a node really gets on this host to pick the
# time dilation.
PROFILES = {
    "duo256m": {"cpu": 0.25, "memory": "200M", "device": "duo256m"},
    "pi5": {"cpu": 0.5, "memory": "1G", "device": "pi5"},
}
# Scheduler slice for node tasks unless the config says otherwise. With HZ=1000 a
# 0.3 ms slice gives 1 ms turns between busy nodes on a CPU (docs/results/emulator-checks.md, scheduling).
DEFAULT_SLICE = "0.3ms"
MAX_DILATION = 100

# resctrl (AMD L3 QoS): 16 classes of service, one kept by the root group; a bandwidth limit
# applies to all the threads of a class on one CCD together; L3 has 16 ways of 2 MB per CCD, a group gets one.
RDT_GROUPS = 15
RDT_SUPPLY_GBS = 50     # what all of a CCD's groups may draw at once, under its ~55 GB/s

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


def _profile(name, prof):
    """a profile with its device's memory bandwidth as mem_bw"""
    prof = dict(prof)
    device = prof.pop("device", None)
    if device is not None:
        if device not in DEVICES:
            raise ConfigError(f"profiles.{name}.device: {device!r}, known: {', '.join(DEVICES)}")
        if "mem_bw" in prof:
            raise ConfigError(f"profiles.{name}: device or mem_bw, not both")
        prof["mem_bw"] = DEVICES[device].mem_bw
    return prof


# ---- where nodes go: CPUs in the order nodes are laid onto them (each CPU's CCD and core: emulator/host.py,
# ccd_and_core_of). In pin mode each node is pinned to one logical CPU (several nodes per CPU when a node gets less
# than a whole CPU) or to several CPUs (when it gets more); in quota mode every node may run on all the experiment's
# CPUs and cpu.max limits it.

def order(cpus, info, placement):
    """Logical CPUs in the order nodes are laid onto them.

    ccd:       both threads of a core next to each other, cores in order, CCD by CCD
    spread:    first thread of every core, then the second threads
    (interleave: as spread)
    """
    by_core = {}
    for c in sorted(cpus):
        by_core.setdefault(info[c][:2], []).append(c)
    cores = sorted(by_core)                       # (ccd, core) in order
    if placement == "ccd":
        return [c for k in cores for c in by_core[k]]
    if placement in ("spread", "interleave"):
        width = max(len(v) for v in by_core.values())
        return [by_core[k][t] for t in range(width) for k in cores if t < len(by_core[k])]
    raise ValueError(placement)


def place(n_nodes, share, cpus, info, placement, mode):
    """Per-node CPU lists. share is the CPU share per node (a Fraction).

    interleave (share at most 1): node i on the CPU i mod n in the spread order, so nodes next to each
    other are on different cores (a stage's nodes compute at once; stages take turns)"""
    if mode == "quota":
        return [list(cpus)] * n_nodes
    if placement == "interleave":
        if share > 1:
            raise ValueError(f"placement interleave: one thread or a share of one per node, not {share}")
        seq = order(cpus, info, "spread")
        return [[seq[i % len(seq)]] for i in range(n_nodes)]
    seq = order(cpus, info, placement)
    if share >= 1:
        k = int(share)
        return [seq[i * k:(i + 1) * k] for i in range(n_nodes)]
    per_cpu = int(1 / share)                      # nodes sharing one logical CPU
    return [[seq[i // per_cpu]] for i in range(n_nodes)]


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


def rdt_groups(nodes, cpu_info, profile, dilation):
    """resctrl groups that cap every node's memory bandwidth at its profile's mem_bw / dilation, and its L3 share (a way
    of 2 MB a group).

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
    groups = [{"name": rdt_group_name(k), "ccds": {}} for k in range(slots)]
    for ccd, keys in sorted(by_ccd.items()):
        total = 0.0
        for k, (_, key) in enumerate(sorted(keys)):
            ns = sets[key][2]
            gbs = (profile["mem_bw"] or 0) / dilation
            if gbs <= 0:
                raise ConfigError(f"emulation.rdt: profile {profile['name']!r} has no mem_bw")
            total += gbs
            mask = 1 << k
            groups[k]["ccds"][ccd] = {"mb": max(1, round(gbs * 8)), "l3": f"{mask:x}", "gbs": round(gbs, 3)}
            for n in ns:
                n["rdt"] = groups[k]["name"]
        if total > RDT_SUPPLY_GBS:
            raise ConfigError(f"emulation.rdt: CCD {ccd} groups may draw {total:.1f} GB/s at once, more than "
                              f"{RDT_SUPPLY_GBS}; raise emulation.dilation")
    return {"groups": groups}


def build(cfg, limits, cpu_info):
    """limits: {"cpus": [allowed logical CPUs], "memory": bytes or None};
    cpu_info: cpus.ccd_and_core_of() for those CPUs."""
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
        share = share_of(prof["cpu"])
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise ConfigError(f"profiles.{pname}.cpu: {e}") from e
    mem = _size(prof.get("memory", "1G"), f"profiles.{pname}.memory")
    placement = nodes_cfg.get("placement", "ccd")
    if placement not in PLACEMENTS:
        raise ConfigError(f"nodes.placement: {placement!r}, one of {', '.join(PLACEMENTS)}")

    # CPUs for this experiment, inside the container's cpuset
    want = parse_list(nodes_cfg["cpus"]) if "cpus" in nodes_cfg else list(limits["cpus"])
    outside = sorted(set(want) - set(limits["cpus"]))
    if outside:
        raise ConfigError(f"nodes.cpus: {fmt_list(outside)} are outside the container's cpuset "
                          f"{fmt_list(limits['cpus'])}; widen it with docker update --cpuset-cpus")
    need = count * share
    if need > len(want):
        raise ConfigError(f"{count} nodes need {float(need):g} CPUs, but only "
                          f"{len(want)} are available ({fmt_list(want)})")
    total_mem = count * mem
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
        if not network.TIME.match(slice_s):
            raise ConfigError(f"cpu.slice: {slice_s!r}, expected default or e.g. 0.3ms")
        slice_us = int(network.time_us(slice_s))
        if not 100 <= slice_us <= 100000:
            raise ConfigError(f"cpu.slice: {slice_s!r}, the kernel takes 0.1 ms to 100 ms")
    period_us = 0
    if mode == "quota":
        # cgroup v2: quota >= 1 ms, so the period must be at least 1 ms / share
        period_us = max(int(1000 / share) if share < 1 else 1000,
                        int(network.time_us(cpu_cfg.get("period", "10ms"))))

    # network (emulator/network.py)
    net = cfg.get("network", {})
    try:
        link = network.link_of(net)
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

    placed = place(count, share, want, cpu_info, placement, mode)
    nodes = []
    for i in range(count):
        nodes.append({
            "id": i,
            "ns": node_name(i),       # network namespace and cgroup name
            "cpus": fmt_list(placed[i]),
            "share": float(share),
            "memory": mem,
        })

    try:
        graph = network.build(nodes)
    except ValueError as e:
        raise ConfigError(f"network: {e}") from e
    profile = {"name": pname, "cpu": float(share), "memory": mem, "mem_bw": prof.get("mem_bw")}
    rdt = rdt_groups(nodes, cpu_info, profile, dilation) if use_rdt else None

    return {
        "name": name,
        **graph,
        "link": link,
        "shaping": network.dilate(link, dilation),
        "profile": profile,
        "dilation": float(dilation),
        "rdt": rdt,
        "burn": sorted({c for n in nodes for c in parse_list(n["cpus"])}) if burn else [],
        "cpu": {"mode": mode, "placement": placement, "cpus": fmt_list(want),
                "slice_us": slice_us, "period_us": period_us},
        "nodes": nodes,
    }


# ---- the configs the code makes, and the TOML that records one

DILATION = 4            # pi5-class nodes: 15 x 10 GB/s / 4 = 37.5 GB/s, under what CCD 0 supplies at once
CCD0 = "0-7,32-39"      # both threads of CCD 0's 8 cores: where experiments run unless told otherwise
# wan32()'s: with all 32 nodes streaming at once a node gets ~1.75 GB/s, a Pi 5 ~10 GB/s, so links run 5.7 times
# slower (uv run -m emulator.validate calib). Right only when all nodes run at once: two nodes share each thread
# there, too many for per-node resctrl caps (docs/emulator.md).
WAN32_DILATION = 5.7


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


def nodes_config(name, count, memory, dilation=DILATION, network=None, placement="ccd", cpus=CCD0, device="pi5",
                 rdt=True, share=1):
    """A config of count nodes standing for device (emulator/devices.py), each a share of a hardware thread (1/k:
    placement "interleave" spreads neighbours over cores) on cpus (default CCD 0), memory bandwidth capped by resctrl
    at the device's / dilation (rdt False: no cap); their network emulator/network.py's, with what network gives
    instead ({"delay": "0ms", "loss": "1%"}, ...). placement "ccd": both threads of a core in turn; "spread": one
    thread of every core first."""
    cfg = {"name": name, "nodes": {"count": count, "profile": "pi", "placement": placement, "cpus": cpus},
           "profiles": {"pi": {"cpu": int(share) if share >= 1 else f"1/{round(1 / share)}", "memory": memory,
                               "device": device}},
           "cpu": {"mode": "pin"}, "emulation": {"dilation": dilation, "rdt": rdt}}
    if network:
        cfg["network"] = dict(network)
    return cfg


def wan32(dilation=WAN32_DILATION):
    """The emulator's reference config: 32 pi5 nodes (half a CPU each, two per thread) on CCD 0, on the network's links
    (emulator/network.py), at its time dilation unless another is given (named for it then). What `emulator check` and
    `up` take without a config, and the emulator's own checks (emulator.validate)."""
    return {"name": "wan32" if dilation == WAN32_DILATION else f"wan32-d{dilation:g}".replace(".", "p"),
            "nodes": {"count": 32, "profile": "pi5", "placement": "ccd", "cpus": CCD0},
            "cpu": {"mode": "pin"}, "emulation": {"dilation": dilation}}
