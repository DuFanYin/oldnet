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
    "duo256m": {"cpu": 0.25, "memory": "200M", "device": "duo256m"},
    "pi5": {"cpu": 0.5, "memory": "1G", "device": "pi5"},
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


def _link(spec):
    """the network section's link (emulator/network.py's LINK unless given), checked"""
    if not isinstance(spec, dict):
        raise ConfigError("network: expected a table")
    unknown = set(spec) - set(network.LINK) - {"impl"}
    if unknown:
        raise ConfigError(f"network: unknown keys {sorted(unknown)}")
    link = {k: spec.get(k, v) for k, v in network.LINK.items()}
    for k in ("up", "down"):
        if not _RATE.match(str(link[k])):
            raise ConfigError(f"network.{k}: {link[k]!r}, expected e.g. 20mbit")
    for k in ("delay", "jitter"):
        if not _TIME.match(str(link[k])):
            raise ConfigError(f"network.{k}: {link[k]!r}, expected e.g. 20ms or 500us")
    if not _PCT.match(str(link["loss"])) or float(link["loss"][:-1]) >= 100:
        raise ConfigError(f"network.loss: {link['loss']!r}, expected e.g. 0.1% (under 100%)")
    if not isinstance(link["burst"], (int, float)) or link["burst"] < 1:
        raise ConfigError(f"network.burst: {link['burst']!r}, the packets a run of loss has on average, 1 or more")
    return link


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


def rate_bps(s):
    v, unit = re.match(r"^(\d+(?:\.\d+)?)(bit|kbit|mbit|gbit)$", s).groups()
    return float(v) * {"bit": 1, "kbit": 1e3, "mbit": 1e6, "gbit": 1e9}[unit]


def dilate(link, f):
    """A node's link as tc should shape it (emulator/netem.py) when time runs f times slower: delays x f, rates / f. Up:
    netem's delay, the network's and the jitter's mean, and its spread about it, the mean; the loss. Down: the rate."""
    jitter = time_us(link["jitter"])
    return {"up": {"rate": f"{rate_bps(link['up']) / f:.0f}bit",
                   "delay": f"{(time_us(link['delay']) + jitter) * f:.1f}us",
                   "jitter": f"{jitter * f:.1f}us",
                   "loss": link["loss"], "burst": link["burst"]},
            "down": {"rate": f"{rate_bps(link['down']) / f:.0f}bit"}}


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
    groups = [{"name": f"oldnet-g{k}", "racks": {}} for k in range(slots)]
    for ccd, keys in sorted(by_ccd.items()):
        total = 0.0
        for k, (_, key) in enumerate(sorted(keys)):
            ns = sets[key][2]
            gbs = max(profiles[n["profile"]].get("mem_bw", 0) for n in ns) / dilation
            if gbs <= 0:
                raise ConfigError(f"emulation.rdt: profile {ns[0]['profile']!r} has no mem_bw")
            total += gbs
            mask = ((1 << l3_ways) - 1) << (k * l3_ways)
            groups[k]["racks"][ccd] = {"mb": max(1, round(gbs * 8)), "l3": f"{mask:x}", "gbs": round(gbs, 3)}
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
        share = cpumod.share_of(prof["cpu"])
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
    impl = net.get("impl", "netem") if isinstance(net, dict) else None
    if impl not in IMPLS:
        raise ConfigError(f"network.impl: {impl!r}, supported: {', '.join(IMPLS)}")
    link = _link(net)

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
    l3_ways = emu.get("l3_ways", 1)
    if use_rdt and mode != "pin":
        raise ConfigError("emulation.rdt needs cpu.mode pin (groups follow the CPUs nodes are pinned to)")
    if not isinstance(l3_ways, int) or not 1 <= l3_ways <= L3_WAYS:
        raise ConfigError(f"emulation.l3_ways: an integer from 1 to {L3_WAYS}")
    burn = emu.get("burn", False)
    if burn and mode != "pin":
        raise ConfigError("emulation.burn needs cpu.mode pin (a burner on each of the nodes' CPUs)")

    placed = cpumod.place(count, share, want, cpu_info, placement, mode)
    nodes = []
    for i in range(count):
        nodes.append({
            "id": i,
            "ns": f"n{i}",            # network namespace and cgroup name
            "cpus": fmt_list(placed[i]),
            "profile": pname,
            "share": float(share),
            "memory": mem,
        })

    try:
        graph = network.build(nodes, link, lambda ln: dilate(ln, dilation))
    except ValueError as e:
        raise ConfigError(f"network: {e}") from e
    rdt = rdt_groups(nodes, cpu_info, profiles, dilation, l3_ways) if use_rdt else None

    return {
        "name": name,
        "impl": impl,
        **graph,
        "link": link,
        "profile": {"name": pname, "cpu": float(share), "memory": mem, "mem_bw": prof.get("mem_bw")},
        "dilation": float(dilation),
        "rdt": rdt,
        "burn": sorted({c for n in nodes for c in parse_list(n["cpus"])}) if burn else [],
        "cpu": {"mode": mode, "placement": placement, "cpus": fmt_list(want),
                "slice_us": slice_us, "period_us": period_us},
        "nodes": nodes,
    }
