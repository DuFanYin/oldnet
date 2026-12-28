"""A config: what is said of an emulated cluster (a dict, the TOML's shape), the profiles its nodes can have, the
configs the code makes (nodes_config(); wan32(), the reference config), and the TOML that records one next to its
results. What is made of one, and what is wrong with one: build.py."""
import json

from emulator.host.this_host import CCD0, STREAM32_GBS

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
    file system, emulator/kernel/storage.py)."""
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
