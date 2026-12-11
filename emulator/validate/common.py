"""What the emulator's checks share: the probes, configs they bring up, a common start time and
the probes' histograms."""
import statistics
import subprocess
import time

from emulator import ROOT
from emulator.devices import DEVICES
from emulator.harness import CCD0, DILATION, config_file, run_nodes

PROBES = ROOT / "emulator" / "validate" / "probes"
BUILD = PROBES / "build"
PI5_CAP = f"{DEVICES['pi5'].mem_bw:g} / {DILATION} = {DEVICES['pi5'].mem_bw / DILATION:g} GB/s"


def build_probes():
    """make the probes, as the repository's owner (the checks run as root)"""
    owner = ROOT.stat()
    subprocess.run(["setpriv", f"--reuid={owner.st_uid}", f"--regid={owner.st_gid}", "--clear-groups",
                    "make", "-s", "-C", str(PROBES)], check=True)


def config(name, count, cpus, share, placement="pack", mode="pin", slice_=None, memory="512M"):
    """count nodes of share CPU each on cpus, no links shaped"""
    c = {"name": name,
         "nodes": {"count": count, "profile": "check", "placement": placement, "cpus": cpus},
         "profiles": {"check": {"cpu": share, "memory": memory}},
         "cpu": {"mode": mode}}
    if slice_:
        c["cpu"]["slice"] = slice_
    return c


def tree32(dilation=None):
    """emulator/topologies/tree32.toml as a dict, on CCD 0 unless it says otherwise, optionally with another
    dilation"""
    cfg = config_file("tree32.toml")
    cfg["nodes"].setdefault("cpus", CCD0)
    if dilation is not None:
        cfg["name"] = f"tree32-d{dilation:g}".replace(".", "p")
        cfg.setdefault("emulation", {})["dilation"] = dilation
    return cfg


def pi5_star(name, count):
    """count pi5 nodes (half a CPU each: two per thread) on CCD 0, one switch with emulator/topologies/tree32.toml's
    access links, the usual dilation, resctrl caps"""
    return {"name": name, "nodes": {"count": count, "profile": "pi5", "placement": "ccd", "cpus": CCD0},
            "network": {"topology": "star", "access": config_file("tree32.toml")["network"]["access"]},
            "emulation": {"dilation": DILATION, "rdt": True}}


def start_at(delay=2.0):
    """A common start time on CLOCK_MONOTONIC, which every node shares with us."""
    return time.monotonic_ns() + int(delay * 1e9)


def late(res):
    """the most any node started after the common start (us)"""
    return max(r.get("late_us", 0) for r in res.values())


def by_cpu(topo):
    """Node ids grouped by the CPU list they are pinned to."""
    groups = {}
    for n in topo["nodes"]:
        groups.setdefault(n["cpus"], []).append(n["id"])
    return list(groups.values())


def matvec(t, st, mb, d, tag, ids=None):
    """the matvec probe on mb MB of weights in every node (or ids) at once for d s: GB/s of weights
    per node, and how late the latest started"""
    s = start_at()
    ids = ids if ids is not None else [n["id"] for n in st["topo"]["nodes"]]
    r = run_nodes(t, st, {i: [BUILD / "matvec", "--mb", mb, "--start", s, "--dur", d] for i in ids}, tag)
    return [r[i]["weight_gbs"] for i in sorted(r)], late(r)


def hist_merge(hs):
    """the probes' 1 us histograms summed"""
    m = {"b": {}, "over": 0, "max_us": 0.0, "count": 0, "sum_us": 0.0}
    for h in hs:
        for us, c in h["b"]:
            m["b"][us] = m["b"].get(us, 0) + c
        m["over"] += h["over"]
        m["max_us"] = max(m["max_us"], h["max_us"])
        m["count"] += h["count"]
        m["sum_us"] += h["sum_us"]
    return m


def hist_stats(h):
    """Percentiles in us (bucket k holds [k, k+1) us)."""
    n = h["count"]
    if not n:
        return {"count": 0}
    keys = sorted(h["b"])

    def pct(p):
        acc = 0
        for k in keys:
            acc += h["b"][k]
            if acc >= p / 100 * n:
                return k
        return h["max_us"]
    return {"count": n, "mean": round(h["sum_us"] / n, 1), "p50": pct(50), "p90": pct(90),
            "p99": pct(99), "p999": pct(99.9), "max": round(h["max_us"], 1)}


def fmt_stats(s):
    if not s["count"]:
        return "none"
    return (f"n={s['count']} mean {s['mean']} p50 {s['p50']} p90 {s['p90']} p99 {s['p99']} "
            f"p99.9 {s['p999']} max {s['max']} us")


def spread_stats(xs):
    return {"mean": round(statistics.mean(xs), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}
