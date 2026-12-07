"""Read an experiment config and work out the nodes, groups, addresses, links and CPUs.

build() is pure: the container's limits and the CPU topology come in as
arguments, so a config can be checked without touching the system.
"""
import ipaddress
import re
import tomllib

import cpus as cpumod

# 10.1.0.0/16: one L2 segment for every topology, room for 65534 nodes.
SUBNET = ipaddress.ip_network("10.1.0.0/16")
TOPOLOGIES = ("star", "tree")
IMPLS = ("netem",)
PLACEMENTS = ("ccd", "spread", "pack")
CPU_MODES = ("share", "quota")
MAX_NODES = 4096

# Built-in node profiles. mem_bw is the memory bandwidth of the machine the node stands
# for (GB/s, order of magnitude from public numbers): decode is bound by it, and
# `bench/stage0.py calib` compares it with what a node really gets on this host to
# pick the time dilation.
PROFILES = {
    "pi4": {"cpu": 0.25, "memory": "1G", "mem_bw": 4},
    "pi5": {"cpu": 0.5, "memory": "1G", "mem_bw": 10},
    "laptop": {"cpu": 1, "memory": "2G", "mem_bw": 20},
}
# Scheduler slice for node tasks unless the config says otherwise. With HZ=1000 a
# 0.3 ms slice gives 1 ms turns between busy nodes on a CPU (docs/stage0-results.md, V2).
DEFAULT_SLICE = "0.3ms"
MAX_DILATION = 100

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


def _time_us(s):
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


def rate_bps(s):
    v, unit = re.match(r"^(\d+(?:\.\d+)?)(bit|kbit|mbit|gbit)$", s).groups()
    return float(v) * {"bit": 1, "kbit": 1e3, "mbit": 1e6, "gbit": 1e9}[unit]


def dilate(link, f):
    """A link as tc should shape it when time runs f times slower: delays x f, rate / f."""
    return {"rate": f"{rate_bps(link['rate']) / f:.0f}bit",
            "delay": f"{_time_us(link['delay']) * f:.1f}us",
            "jitter": f"{_time_us(link['jitter']) * f:.1f}us",
            "loss": link["loss"]}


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
    profiles = {**PROFILES, **cfg.get("profiles", {})}
    pname = nodes_cfg.get("profile", "pi5")
    if pname not in profiles:
        raise ConfigError(f"nodes.profile: {pname!r}, known: {', '.join(sorted(profiles))}")
    prof = profiles[pname]
    try:
        share = cpumod.share_of(prof["cpu"])
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise ConfigError(f"profiles.{pname}.cpu: {e}")
    mem = _size(prof.get("memory", "1G"), f"profiles.{pname}.memory")
    placement = nodes_cfg.get("placement", "ccd")
    if placement not in PLACEMENTS:
        raise ConfigError(f"nodes.placement: {placement!r}, one of {', '.join(PLACEMENTS)}")

    # CPUs for this experiment, inside the container's cpuset
    want = cpumod.parse_list(nodes_cfg["cpus"]) if "cpus" in nodes_cfg else list(limits["cpus"])
    outside = sorted(set(want) - set(limits["cpus"]))
    if outside:
        raise ConfigError(f"nodes.cpus: {cpumod.fmt_list(outside)} are outside the container's cpuset "
                          f"{cpumod.fmt_list(limits['cpus'])}; widen it with docker update --cpuset-cpus")
    need = count * share
    if need > len(want):
        raise ConfigError(f"{count} nodes x {float(share):g} CPU = {float(need):g} CPUs, but only "
                          f"{len(want)} are available ({cpumod.fmt_list(want)})")
    if limits.get("memory") and count * mem > limits["memory"]:
        raise ConfigError(f"{count} nodes x {mem >> 20} MiB = {count * mem >> 20} MiB, more than the "
                          f"container's {limits['memory'] >> 20} MiB")

    cpu_cfg = cfg.get("cpu", {})
    mode = cpu_cfg.get("mode", "share")
    if mode not in CPU_MODES:
        raise ConfigError(f"cpu.mode: {mode!r}, one of {', '.join(CPU_MODES)}")
    slice_us = 0
    slice_s = cpu_cfg.get("slice", DEFAULT_SLICE)
    if slice_s != "default":                      # "default": the kernel's own slice
        if not _TIME.match(slice_s):
            raise ConfigError(f"cpu.slice: {slice_s!r}, expected default or e.g. 0.3ms")
        slice_us = int(_time_us(slice_s))
        if not 100 <= slice_us <= 100000:
            raise ConfigError(f"cpu.slice: {slice_s!r}, the kernel takes 0.1 ms to 100 ms")
    period_us = 0
    if mode == "quota":
        # cgroup v2: quota >= 1 ms, so the period must be at least 1 ms / share
        period_us = max(int(1000 / share) if share < 1 else 1000,
                        int(_time_us(cpu_cfg.get("period", "10ms"))))

    # network
    net = cfg.get("network", {})
    topology = net.get("topology", "star")
    if topology not in TOPOLOGIES:
        raise ConfigError(f"network.topology: {topology!r}, one of {', '.join(TOPOLOGIES)}")
    impl = net.get("impl", "netem")
    if impl not in IMPLS:
        raise ConfigError(f"network.impl: {impl!r}, supported: {', '.join(IMPLS)}")
    access = _link(net.get("access", {}), "network.access", "1gbit")
    group_size = count
    uplink = None
    if topology == "tree":
        group_size = net.get("group_size")
        if not isinstance(group_size, int) or group_size < 1 or count % group_size:
            raise ConfigError(f"network.group_size: must divide nodes.count ({count})")
        uplink = _link(net.get("uplink", {}), "network.uplink", "10gbit")
    n_groups = count // group_size

    # time dilation: links run f times slower in wall-clock time, so that compute and
    # communication keep the ratio they have on the machines the nodes stand for
    emu = cfg.get("emulation", {})
    unknown = set(emu) - {"dilation"}
    if unknown:
        raise ConfigError(f"emulation: unknown keys {sorted(unknown)}")
    dilation = emu.get("dilation", 1)
    if not isinstance(dilation, (int, float)) or not 1 <= dilation <= MAX_DILATION:
        raise ConfigError(f"emulation.dilation: a number from 1 to {MAX_DILATION}")

    placed = cpumod.place(count, share, want, cpu_info, placement, mode)
    hosts = SUBNET.hosts()
    nodes = []
    for i in range(count):
        nodes.append({
            "id": i,
            "ns": f"swn{i}",          # network namespace and cgroup name
            "veth": f"swn{i}h",       # bridge-side end of the node's veth; the node side is eth0
            "ip": str(next(hosts)),
            "group": i // group_size,
            "cpus": cpumod.fmt_list(placed[i]),
        })

    warnings = []
    if placement == "ccd" and mode == "share":
        for g in range(n_groups):
            ccds = {cpu_info[c][0] for n in nodes if n["group"] == g for c in cpumod.parse_list(n["cpus"])}
            if len(ccds) > 1:
                warnings.append(f"group {g} spans CCDs {sorted(ccds)}")

    if topology == "star":
        bridges = ["swcore"]
    else:
        bridges = ["swcore"] + [f"swg{g}" for g in range(n_groups)]
    return {
        "name": name,
        "topology": topology,
        "impl": impl,
        "prefixlen": SUBNET.prefixlen,
        "bridges": bridges,
        "groups": n_groups,
        "group_size": group_size,
        "access": access,
        "uplink": uplink,
        "profile": {"name": pname, "cpu": float(share), "memory": mem, "mem_bw": prof.get("mem_bw")},
        "dilation": float(dilation),
        # what tc gets: the links above, dilated
        "shaping": {"access": dilate(access, dilation), "uplink": dilate(uplink, dilation) if uplink else None},
        "cpu": {"mode": mode, "placement": placement, "cpus": cpumod.fmt_list(want),
                "slice_us": slice_us, "period_us": period_us},
        "nodes": nodes,
        "warnings": warnings,
    }
